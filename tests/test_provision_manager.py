"""Comprehensive tests for the Smart GPU Hunting / ProvisionManager engine (100% mocked, zero billable calls)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional

import pytest
from httpx import ASGITransport, AsyncClient

from backend.colab_cli import (
    ColabCLIError,
    CommandResult,
    classify_provision_error,
    default_fallback_chain,
)
from backend.config import SecretsManager
from backend.main import create_app
from backend.models import (
    AcquirePolicy,
    ColabSession,
    DeploymentRecord,
    GpuDeviceInfo,
    GpuInspectResult,
    ProvisionRequest,
)
from backend.provision_manager import ProvisionManager, build_candidate_plan
from backend.state_store import StateStore
from tests.test_adopt import FakeAdoptableColabClient
from tests.test_api_proxy import FakeTunnelManager


# ---------------------------------------------------------------------------
# Programmable Mock Colab Client
# ---------------------------------------------------------------------------


class ScriptedColabClient(FakeAdoptableColabClient):
    """Fake ColabCLIClient with programmable create_session behavior per call."""

    def __init__(
        self,
        *,
        sessions: Optional[List[ColabSession]] = None,
        create_handler: Optional[Callable[..., Any]] = None,
        gpu_device_name: Optional[str] = None,
    ) -> None:
        super().__init__(sessions=sessions)
        self._create_handler = create_handler
        self._gpu_device_name = gpu_device_name
        self.create_attempts: List[tuple[str, str, Optional[str], bool]] = []
        self.remote_scripts: List[str] = []

    async def create_session(
        self,
        *,
        session_name: str,
        accelerator_type: str = "cpu",
        accelerator: Optional[str] = None,
        high_mem: bool = False,
        on_line=None,
    ):
        self.create_attempts.append((session_name, accelerator_type, accelerator, high_mem))
        if self._create_handler is not None:
            result = self._create_handler(
                self,
                attempt_index=len(self.create_attempts),
                session_name=session_name,
                accelerator_type=accelerator_type,
                accelerator=accelerator,
                high_mem=high_mem,
            )
            if asyncio.iscoroutine(result):
                result = await result
            if isinstance(result, Exception):
                raise result
            if isinstance(result, CommandResult):
                return result
        return await super().create_session(
            session_name=session_name,
            accelerator_type=accelerator_type,
            accelerator=accelerator,
            high_mem=high_mem,
            on_line=on_line,
        )

    async def inspect_gpu(self, session: str, *, force: bool = False, identity: Optional[str] = None) -> GpuInspectResult:
        sess = next((s for s in self._sessions if s.name == session), None)
        hw = (sess.hardware if sess else "T4").upper()
        name = self._gpu_device_name or {
            "T4": "Tesla T4",
            "L4": "NVIDIA L4",
            "A100": "NVIDIA A100-SXM4-40GB",
            "H100": "NVIDIA H100 80GB HBM3",
        }.get(hw, "Tesla T4")
        mem_mb = {"T4": 15360, "L4": 23034, "A100": 40960, "H100": 81559}.get(hw, 15360)
        return GpuInspectResult(
            session=session,
            has_gpu=True,
            devices=[
                GpuDeviceInfo(
                    name=name,
                    memory_total_mb=mem_mb,
                    memory_used_mb=512,
                    memory_free_mb=mem_mb - 512,
                    utilization_gpu_pct=3,
                    temperature_c=40,
                    driver_version="535.104",
                )
            ],
            raw_output=f"{name}, {mem_mb}, 512, {mem_mb - 512}, 3, 40, 535.104",
        )

    async def run_remote_bash(self, session: str, script: str, *, force: bool = False, identity=None, timeout=60.0, on_line=None):
        self.remote_scripts.append(script)
        return await super().run_remote_bash(
            session,
            script,
            force=force,
            identity=identity,
            timeout=timeout,
            on_line=on_line,
        )


# ---------------------------------------------------------------------------
# 1. Error Classification & Candidate Planning Unit Tests
# ---------------------------------------------------------------------------


def test_classify_provision_error_real_colab_cli_v081_messages():
    # Real HTTP 503 message from google-colab-cli v0.8.1 (contains TOS hint text, MUST be capacity_transient!)
    msg_503 = (
        "[colab] Backend returned HTTP 503 while allocating A100. "
        "If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ "
        "once in a browser to accept the Colab Terms of Service. Otherwise, capacity for this runtime may "
        "be temporarily unavailable; wait and retry, try another accelerator or omit --high-mem, or check `colab sessions`."
    )
    c503 = classify_provision_error(msg_503, returncode=1)
    assert c503.kind == "capacity_transient"
    assert c503.http_status == 503
    assert c503.retryable is True

    # Real TooManyAssignmentsError / precondition failed message
    msg_precond = (
        "[colab] Allocation refused (precondition failed). This can mean too many active sessions, "
        "or a temporary usage or capacity limit for the requested runtime."
    )
    c_pre = classify_provision_error(msg_precond, returncode=1)
    assert c_pre.kind == "capacity_transient"
    assert c_pre.retryable is True

    # Real ReadTimeout message
    msg_timeout = (
        "[colab] Allocation request for A100 timed out. "
        "Run `colab sessions` to check if an assignment succeeded on the server."
    )
    c_to = classify_provision_error(msg_timeout, returncode=1)
    assert c_to.kind == "timeout_ambiguous"
    assert c_to.retryable is True

    # Subprocess timeout returncode=-1
    c_sub_to = classify_provision_error("Command timed out after 180.0s: colab new", returncode=-1, error_code="timeout")
    assert c_sub_to.kind == "timeout_ambiguous"

    # Real HTTP 400 Backend rejected accelerator
    msg_400 = (
        "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement "
        "for this accelerator on your account. Try a different one (e.g. --gpu T4)."
    )
    c400 = classify_provision_error(msg_400, returncode=1)
    assert c400.kind == "entitlement_rejected"
    assert c400.ineligible_accelerator is True
    assert c400.retryable is False

    # OAuth / Auth expired
    c_auth = classify_provision_error("HTTP 401 Unauthorized: OAuth refresh token expired; run colab login", returncode=1)
    assert c_auth.kind == "auth_or_fatal"
    assert "colab login" in c_auth.summary_zh

    # Standalone TOS error (no 502/503/504)
    c_tos = classify_provision_error("Error: User must accept Terms of Service first", returncode=1)
    assert c_tos.kind == "auth_or_fatal"
    assert "服务条款" in c_tos.summary_zh


def test_default_fallback_chains_and_candidate_plan():
    assert default_fallback_chain("H100") == ["A100", "L4", "T4"]
    assert default_fallback_chain("A100") == ["L4", "T4"]
    assert default_fallback_chain("L4") == ["T4"]
    assert default_fallback_chain("G4") == ["L4", "T4"]
    assert default_fallback_chain("T4") == []

    # Default smart chain with high_mem drop
    cands = build_candidate_plan(
        accelerator_type="gpu",
        accelerator="A100",
        high_mem=True,
        policy=AcquirePolicy(drop_high_mem_fallback=True, fallback_accelerators=None),
    )
    assert [(c.accelerator, c.high_mem) for c in cands] == [
        ("A100", True),
        ("A100", False),
        ("L4", False),
        ("T4", False),
    ]

    # Explicit empty fallback_accelerators -> strict primary only
    strict = build_candidate_plan(
        accelerator_type="gpu",
        accelerator="A100",
        high_mem=True,
        policy=AcquirePolicy(drop_high_mem_fallback=False, fallback_accelerators=[]),
    )
    assert [(c.accelerator, c.high_mem) for c in strict] == [("A100", True)]


# ---------------------------------------------------------------------------
# 2. Transient Capacity Error Retry Succeeding on Attempt 3
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transient_capacity_retry_succeeds_on_attempt_3(tmp_path):
    store = StateStore(tmp_path / "state.json")

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        if attempt_index == 1:
            return ColabCLIError("[colab] Backend returned HTTP 503 while allocating T4. capacity temporarily unavailable.")
        if attempt_index == 2:
            return ColabCLIError("[colab] Allocation refused (precondition failed). TooManyAssignmentsError")
        return None  # Attempt 3 succeeds

    colab = ScriptedColabClient(create_handler=handler)
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="retry-t4",
        accelerator_type="gpu",
        accelerator="T4",
        high_mem=False,
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            auto_retry=True,
            initial_backoff_sec=0.01,
            max_backoff_sec=0.02,
            fallback_accelerators=[],
        ),
    )
    started = await mgr.start_job(req)
    final = await mgr.wait_for_job(started.job_id)

    assert final.status == "succeeded"
    assert final.round_num == 3
    assert final.attempt_count == 3
    assert final.acquired_session_name == "retry-t4"
    assert final.acquired_hardware == "T4"
    assert final.acquired_source == "created"
    assert final.fell_back is False
    assert len(colab.create_attempts) == 3


# ---------------------------------------------------------------------------
# 3. --high-mem Drop Fallback Succeeding on Standard RAM
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drop_high_mem_fallback_succeeds_on_standard_ram(tmp_path):
    store = StateStore(tmp_path / "state.json")

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        if high_mem:
            return ColabCLIError(
                "[colab] Backend returned HTTP 502 while allocating A100. try another accelerator or omit --high-mem"
            )
        return None  # Standard A100 succeeds

    colab = ScriptedColabClient(create_handler=handler)
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="a100-drop-hm",
        accelerator_type="gpu",
        accelerator="A100",
        high_mem=True,
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            auto_retry=True,
            initial_backoff_sec=0.01,
            max_backoff_sec=0.02,
            drop_high_mem_fallback=True,
            fallback_accelerators=["L4", "T4"],
        ),
    )
    started = await mgr.start_job(req)
    final = await mgr.wait_for_job(started.job_id)

    assert final.status == "succeeded"
    assert final.attempt_count == 2
    assert colab.create_attempts == [
        ("a100-drop-hm", "gpu", "A100", True),
        ("a100-drop-hm", "gpu", "A100", False),
    ]
    assert final.acquired_hardware == "A100"
    assert final.acquired_high_mem is False
    assert final.fell_back is True


# ---------------------------------------------------------------------------
# 4. Fallback Chain Stepping Down & Skipping HTTP 400 Rejected GPU
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fallback_chain_and_skip_http_400_entitlement_on_later_rounds(tmp_path):
    store = StateStore(tmp_path / "state.json")
    a100_calls = 0
    l4_calls = 0

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        nonlocal a100_calls, l4_calls
        if accelerator == "H100":
            return ColabCLIError(
                "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator."
            )
        if accelerator == "A100":
            a100_calls += 1
            return ColabCLIError("[colab] Backend returned HTTP 503 while allocating A100.")
        if accelerator == "L4":
            l4_calls += 1
            if l4_calls == 1:
                # Round 1: L4 also temporarily busy -> triggers Round 2!
                return ColabCLIError("[colab] Backend returned HTTP 504 while allocating L4.")
            return None  # Round 2: L4 succeeds!
        return ColabCLIError("unexpected gpu")

    colab = ScriptedColabClient(create_handler=handler)
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="hunt-chain",
        accelerator_type="gpu",
        accelerator="H100",
        high_mem=True,
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            auto_retry=True,
            initial_backoff_sec=0.01,
            max_backoff_sec=0.02,
            drop_high_mem_fallback=True,
            fallback_accelerators=["A100", "L4"],
        ),
    )
    started = await mgr.start_job(req)
    final = await mgr.wait_for_job(started.job_id)

    assert final.status == "succeeded"
    assert final.round_num == 2
    assert final.acquired_hardware == "L4"
    assert final.fell_back is True
    assert "H100" in final.ineligible_accelerators

    # Verify H100 was tried ONLY ONCE (skipped both H100 standard in Round 1 AND completely skipped in Round 2!)
    tried_gpus = [(acc, hm) for (_, _, acc, hm) in colab.create_attempts]
    assert tried_gpus == [
        ("H100", True),   # Round 1: HTTP 400 -> marked ineligible immediately!
        ("A100", False),  # Round 1: HTTP 503
        ("L4", False),    # Round 1: HTTP 504
        ("A100", False),  # Round 2: H100 skipped! A100 HTTP 503
        ("L4", False),    # Round 2: L4 succeeds!
    ]


# ---------------------------------------------------------------------------
# 5. Timeout Leak Guard -> Auto-Adopt Orphan Instead of Spawning 2nd GPU
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_leak_guard_auto_adopts_new_server_orphan(tmp_path):
    store = StateStore(tmp_path / "state.json")

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        # Simulate server actually creating an orphan VM even though HTTP client hit ReadTimeout!
        client._sessions.append(
            ColabSession(
                name="?",
                endpoint="m-s-ghost-a100",
                hardware="A100",
                shape="STANDARD",
                variant="GPU",
                is_orphan=True,
            )
        )
        return ColabCLIError(
            "[colab] Allocation request for A100 timed out. Run `colab sessions` to check if an assignment succeeded."
        )

    colab = ScriptedColabClient(
        sessions=[
            ColabSession(name="existing-cpu", endpoint="m-s-old-cpu", hardware="CPU", is_orphan=False),
        ],
        create_handler=handler,
    )
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="safe-a100",
        accelerator_type="gpu",
        accelerator="A100",
        high_mem=False,
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            auto_retry=True,
            initial_backoff_sec=0.01,
            max_backoff_sec=0.02,
            fallback_accelerators=["L4", "T4"],
        ),
    )
    started = await mgr.start_job(req)
    final = await mgr.wait_for_job(started.job_id)

    assert final.status == "succeeded"
    # MUST NOT call create_session a second time!
    assert len(colab.create_attempts) == 1
    assert final.acquired_source == "adopted_timeout"
    assert final.acquired_session_name == "safe-a100"
    assert final.acquired_endpoint == "m-s-ghost-a100"
    assert final.acquired_hardware == "A100"
    assert any(c[0] == "adopt" and c[1][0] == "m-s-ghost-a100" for c in colab.calls)
    assert "safe-a100" in store.list_adopted_sessions()


# ---------------------------------------------------------------------------
# 6. Reuse Existing Idle / Web Orphan GPU Without Creating New VM
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reuse_existing_idle_and_orphan_skips_deployed_and_busy(tmp_path):
    store = StateStore(tmp_path / "state.json")
    # Mark `deployed-a100` as already having an active model deployment -> must NOT be reused!
    store.upsert_deployment(
        DeploymentRecord(
            session_name="deployed-a100",
            engine="vllm",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            remote_port=8000,
            local_port=18001,
        )
    )

    # Case A: Reuse an un-adopted `[?]` web orphan matching fallback L4 while A100 is busy/deployed
    colab_orphan = ScriptedColabClient(
        sessions=[
            ColabSession(name="deployed-a100", endpoint="m-s-dep", hardware="A100", status="IDLE"),
            ColabSession(name="busy-a100", endpoint="m-s-busy", hardware="A100", status="BUSY (train.py)"),
            ColabSession(name="?", endpoint="m-s-web-l4", hardware="L4", shape="STANDARD", variant="GPU", is_orphan=True),
        ]
    )
    mgr_a = ProvisionManager(colab_client=colab_orphan, state_store=store)
    req_a = ProvisionRequest(
        session_name="reuse-l4",
        accelerator_type="gpu",
        accelerator="A100",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            reuse_existing_idle=True,
            fallback_accelerators=["L4", "T4"],
            initial_backoff_sec=0.01,
        ),
    )
    final_a = await mgr_a.wait_for_job((await mgr_a.start_job(req_a)).job_id)

    assert final_a.status == "succeeded"
    assert len(colab_orphan.create_attempts) == 0
    assert final_a.acquired_source == "reused_orphan"
    assert final_a.acquired_session_name == "reuse-l4"
    assert final_a.acquired_hardware == "L4"
    assert final_a.fell_back is True
    assert "reuse-l4" in store.list_adopted_sessions()

    # Case B: Reuse an already managed idle primary GPU immediately
    colab_idle = ScriptedColabClient(
        sessions=[
            ColabSession(name="idle-l4", endpoint="m-s-idle-l4", hardware="L4", shape="STANDARD", status="IDLE"),
        ]
    )
    mgr_b = ProvisionManager(colab_client=colab_idle, state_store=store)
    req_b = ProvisionRequest(
        session_name="new-l4",
        accelerator_type="gpu",
        accelerator="L4",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(reuse_existing_idle=True, initial_backoff_sec=0.01),
    )
    final_b = await mgr_b.wait_for_job((await mgr_b.start_job(req_b)).job_id)

    assert final_b.status == "succeeded"
    assert len(colab_idle.create_attempts) == 0
    assert final_b.acquired_source == "reused_idle"
    assert final_b.acquired_session_name == "idle-l4"
    assert final_b.acquired_hardware == "L4"
    assert final_b.fell_back is False


# ---------------------------------------------------------------------------
# 7. Clean Cancellation Mid-Backoff (Immediate Wakeup) & In-Flight Ghost Check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_mid_backoff_wakes_immediately(tmp_path):
    store = StateStore(tmp_path / "state.json")

    def always_busy(client, **kwargs):
        return ColabCLIError("[colab] Backend returned HTTP 503 while allocating A100.")

    colab = ScriptedColabClient(create_handler=always_busy)
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="cancel-me",
        accelerator_type="gpu",
        accelerator="A100",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(
            auto_retry=True,
            initial_backoff_sec=60.0,  # Long backoff to prove instant wakeup!
            max_backoff_sec=60.0,
            fallback_accelerators=[],
        ),
    )
    started = await mgr.start_job(req)

    # Wait until job enters waiting_backoff phase
    for _ in range(50):
        cur = mgr.get_job(started.job_id)
        if cur and cur.phase == "waiting_backoff":
            break
        await asyncio.sleep(0.01)

    t0 = time.monotonic()
    cancelled = await mgr.cancel_job(started.job_id)
    elapsed = time.monotonic() - t0

    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert elapsed < 1.5, f"Expected immediate cancellation wakeup, took {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_cancel_inflight_detects_and_logs_ghost_session(tmp_path):
    store = StateStore(tmp_path / "state.json")
    started_create = asyncio.Event()

    async def slow_create_leaves_ghost(client, *, session_name, **kwargs):
        # Server creates an orphan right before cancellation interrupts the client
        client._sessions.append(
            ColabSession(name="?", endpoint="m-s-inflight-ghost", hardware="A100", is_orphan=True)
        )
        started_create.set()
        await asyncio.sleep(30.0)

    colab = ScriptedColabClient(create_handler=slow_create_leaves_ghost)
    mgr = ProvisionManager(colab_client=colab, state_store=store)

    req = ProvisionRequest(
        session_name="cancel-inflight",
        accelerator_type="gpu",
        accelerator="A100",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(auto_retry=True, initial_backoff_sec=0.01, fallback_accelerators=[]),
    )
    started = await mgr.start_job(req)
    await asyncio.wait_for(started_create.wait(), timeout=2.0)

    cancelled = await mgr.cancel_job(started.job_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert any("m-s-inflight-ghost" in line for line in cancelled.logs)


# ---------------------------------------------------------------------------
# 8. DeployManager Integration: Fallback to T4 Auto-Adjusts vLLM dtype="half"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deploy_manager_fallback_to_t4_auto_adjusts_vllm_dtype_half(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        if accelerator in ("A100", "L4"):
            return ColabCLIError(f"[colab] Backend returned HTTP 503 while allocating {accelerator}.")
        return None  # T4 succeeds!

    colab = ScriptedColabClient(create_handler=handler, gpu_device_name="Tesla T4")
    tunnels = FakeTunnelManager()
    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
    )

    async def _fake_verify(_self, local_port: int, retries: int = 10):
        return ["Qwen/Qwen2.5-7B-Instruct"]

    monkeypatch.setattr(app.state.deployer.__class__, "_verify_local_models", _fake_verify)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.post(
            "/api/deploy",
            json={
                "mode": "provision_and_deploy",
                "session_name": "hunt-deploy-1",
                "accelerator_type": "gpu",
                "accelerator": "A100",
                "high_mem": False,
                "confirm_billing": True,
                "acquire_policy": {
                    "auto_retry": True,
                    "initial_backoff_sec": 0.01,
                    "max_backoff_sec": 0.02,
                    "fallback_accelerators": ["L4", "T4"],
                },
                "config": {
                    "engine": "vllm",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "remote_port": 8000,
                    "dtype": "bfloat16",
                    "set_as_active": True,
                },
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        snap: Dict[str, Any] = {}
        for _ in range(60):
            jr = await ac.get(f"/api/deploy/{job_id}")
            snap = jr.json()
            if snap["status"] in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.03)

        assert snap["status"] == "succeeded", snap
        assert snap["requested_gpu"] == "A100"
        assert snap["actual_gpu"] == "T4"
        assert any("检测到实际获取到 T4，已自动将 vLLM dtype 调整为 half 以兼容 sm_75" in line for line in snap["logs"])

        # Verify generated vLLM launch script actually passed `--dtype half` (and NOT bfloat16)
        launch_scripts = [s for s in colab.remote_scripts if "vllm" in s and "--dtype" in s]
        assert launch_scripts, "Expected a vLLM launch script with --dtype"
        assert "--dtype half" in launch_scripts[-1]
        assert "--dtype bfloat16" not in launch_scripts[-1]

        dep = store.get_deployment("hunt-deploy-1")
        assert dep is not None
        assert dep.requested_gpu == "A100"
        assert dep.actual_gpu == "T4"
        assert dep.config.get("dtype") == "half"


# ---------------------------------------------------------------------------
# 9. REST & SSE Endpoints + Backward Compatibility of POST /api/colab/sessions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_provision_rest_sse_endpoints_and_legacy_sessions_compat(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    tunnels = FakeTunnelManager()

    call_counter = {"n": 0}

    def handler(client, *, attempt_index, session_name, accelerator_type, accelerator, high_mem):
        call_counter["n"] += 1
        if session_name == "rest-hunt" and call_counter["n"] == 1:
            return ColabCLIError("[colab] Backend returned HTTP 503 while allocating L4.")
        if session_name == "rest-cancel":
            return ColabCLIError("[colab] Backend returned HTTP 503 while allocating A100.")
        return None

    colab = ScriptedColabClient(create_handler=handler)
    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # 1. confirm_billing guard returns 400
        r_guard = await ac.post(
            "/api/colab/provision/jobs",
            json={"session_name": "no-confirm", "accelerator_type": "gpu", "accelerator": "L4", "confirm_billing": False},
        )
        assert r_guard.status_code == 400

        # 2. Invalid accelerator returns 400
        r_bad_gpu = await ac.post(
            "/api/colab/provision/jobs",
            json={"session_name": "bad-gpu", "accelerator_type": "gpu", "accelerator": "RTX5090", "confirm_billing": True},
        )
        assert r_bad_gpu.status_code == 400

        # 3. Start async smart hunt job -> succeeds on fallback T4
        r_start = await ac.post(
            "/api/colab/provision/jobs",
            json={
                "session_name": "rest-hunt",
                "accelerator_type": "gpu",
                "accelerator": "L4",
                "confirm_billing": True,
                "acquire_policy": {
                    "auto_retry": True,
                    "initial_backoff_sec": 0.01,
                    "max_backoff_sec": 0.02,
                    "fallback_accelerators": ["T4"],
                },
            },
        )
        assert r_start.status_code == 200
        job_id = r_start.json()["job_id"]

        # Wait until terminal and inspect GET /jobs & GET /jobs/{id}
        final_job: Dict[str, Any] = {}
        for _ in range(50):
            r_get = await ac.get(f"/api/colab/provision/jobs/{job_id}")
            assert r_get.status_code == 200
            final_job = r_get.json()
            if final_job["status"] in ("succeeded", "failed", "cancelled"):
                break
            await asyncio.sleep(0.02)

        assert final_job["status"] == "succeeded"
        assert final_job["acquired_hardware"] == "T4"
        assert final_job["fell_back"] is True

        r_list = await ac.get("/api/colab/provision/jobs")
        assert r_list.status_code == 200
        assert any(j["job_id"] == job_id for j in r_list.json()["jobs"])

        # 4. SSE log stream replays snapshot + done event cleanly
        sse_lines: List[str] = []
        async with ac.stream("GET", f"/api/colab/provision/jobs/{job_id}/logs") as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            async for line in resp.aiter_lines():
                if line:
                    sse_lines.append(line)
        joined_sse = "\n".join(sse_lines)
        assert "event: snapshot" in joined_sse
        assert "event: done" in joined_sse

        # 5. Cancel endpoint stops a backing-off job cleanly
        r_cancel_start = await ac.post(
            "/api/colab/provision/jobs",
            json={
                "session_name": "rest-cancel",
                "accelerator_type": "gpu",
                "accelerator": "A100",
                "confirm_billing": True,
                "acquire_policy": {
                    "auto_retry": True,
                    "initial_backoff_sec": 60.0,
                    "max_backoff_sec": 60.0,
                    "fallback_accelerators": [],
                },
            },
        )
        assert r_cancel_start.status_code == 200
        cancel_id = r_cancel_start.json()["job_id"]

        for _ in range(50):
            cur = (await ac.get(f"/api/colab/provision/jobs/{cancel_id}")).json()
            if cur["phase"] == "waiting_backoff":
                break
            await asyncio.sleep(0.01)

        r_cancel = await ac.post(f"/api/colab/provision/jobs/{cancel_id}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "cancelled"

        # 6. Unknown job returns 404
        assert (await ac.get("/api/colab/provision/jobs/prov-missing")).status_code == 404
        assert (await ac.post("/api/colab/provision/jobs/prov-missing/cancel")).status_code == 404

        # 7. Legacy POST /api/colab/sessions remains backward compatible (both without & with acquire_policy)
        r_legacy = await ac.post(
            "/api/colab/sessions",
            json={
                "session_name": "legacy-t4",
                "accelerator_type": "gpu",
                "accelerator": "T4",
                "confirm_billing": True,
            },
        )
        assert r_legacy.status_code == 200
        assert r_legacy.json()["session_name"] == "legacy-t4"

        r_legacy_policy = await ac.post(
            "/api/colab/sessions",
            json={
                "session_name": "legacy-policy-t4",
                "accelerator_type": "gpu",
                "accelerator": "T4",
                "confirm_billing": True,
                "acquire_policy": {"auto_retry": False, "fallback_accelerators": []},
            },
        )
        assert r_legacy_policy.status_code == 200
        assert r_legacy_policy.json()["session_name"] == "legacy-policy-t4"
        assert r_legacy_policy.json()["acquired_hardware"] == "T4"
