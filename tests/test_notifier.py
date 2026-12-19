"""Unit and integration tests for WeCom (企业微信群机器人) Webhook notifications."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.colab_cli import CommandResult, ColabCLIError
from backend.config import SecretsManager, mask_wecom_webhook
from backend.deploy_manager import DeployManager
from backend.main import create_app
from backend.models import (
    AcquirePolicy,
    ColabSession,
    DeployConfig,
    DeployRequest,
    GpuDeviceInfo,
    GpuInspectResult,
    ProvisionRequest,
    TunnelInfo,
)
from backend.notifier import WeComNotifier, sanitize_webhook_text, truncate_utf8_bytes
from backend.provision_manager import ProvisionManager
from backend.state_store import StateStore

FAKE_KEY = "fake-wecom-secret-key-cb34"
FAKE_WEBHOOK = f"https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key={FAKE_KEY}"


def _make_mock_factory(handlers: Dict[bool, Any], calls: List[Dict[str, Any]]):
    """Build a client_factory(trust_env) returning httpx.AsyncClient with MockTransport."""

    def factory(trust_env: bool) -> httpx.AsyncClient:
        handler = handlers[trust_env]

        def _wrapped(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else None
            calls.append({"trust_env": trust_env, "url": str(request.url), "json": body})
            return handler(request)

        return httpx.AsyncClient(transport=httpx.MockTransport(_wrapped), trust_env=trust_env)

    return factory


def test_secrets_manager_wecom_read_write_mask_clear_and_0600(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("WECOM_WEBHOOK_URL", raising=False)
    env_file = tmp_path / ".env"
    secrets = SecretsManager(env_file=env_file)

    assert secrets.get_wecom_webhook_url() is None
    summary0 = secrets.public_summary()
    assert summary0["wecom_webhook_configured"] is False
    assert summary0["wecom_webhook_masked"] is None

    # Save webhook URL and verify 0600 permissions + masking + active_secret_values
    secrets.update(wecom_webhook_url=FAKE_WEBHOOK)
    assert env_file.exists()
    mode = stat.S_IMODE(env_file.stat().st_mode)
    assert mode == 0o600

    assert secrets.get_wecom_webhook_url() == FAKE_WEBHOOK
    summary1 = secrets.public_summary()
    assert summary1["wecom_webhook_configured"] is True
    assert summary1["wecom_webhook_masked"] == "https://qyapi.weixin.qq.com/...key=****cb34"
    assert FAKE_KEY not in str(summary1)
    assert FAKE_WEBHOOK not in str(summary1)

    active = secrets.active_secret_values()
    assert FAKE_WEBHOOK in active
    assert FAKE_KEY in active

    # Blank update keeps existing webhook intact
    secrets.update(wecom_webhook_url="", hf_endpoint="https://hf-mirror.com")
    assert secrets.get_wecom_webhook_url() == FAKE_WEBHOOK
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    # Clear removes webhook cleanly
    secrets.update(clear_wecom_webhook_url=True)
    assert secrets.get_wecom_webhook_url() is None
    assert secrets.public_summary()["wecom_webhook_configured"] is False
    assert mask_wecom_webhook(None) is None


def test_truncate_utf8_bytes_and_secret_redaction():
    long_zh = "中文算力提醒测试🚀" * 400
    assert len(long_zh.encode("utf-8")) > 4096
    clipped = truncate_utf8_bytes(long_zh, 4096)
    assert len(clipped.encode("utf-8")) <= 4096
    assert "内容过长已截断" in clipped

    raw_err = f"ConnectError while POST {FAKE_WEBHOOK} (token key={FAKE_KEY})"
    redacted = sanitize_webhook_text(raw_err, webhook_url=FAKE_WEBHOOK)
    assert FAKE_KEY not in redacted
    assert FAKE_WEBHOOK not in redacted
    assert "cb34" not in redacted


@pytest.mark.asyncio
async def test_notifier_direct_first_success(tmp_path: Path):
    secrets = SecretsManager(env_file=tmp_path / ".env")
    secrets.update(wecom_webhook_url=FAKE_WEBHOOK)
    store = StateStore(state_file=tmp_path / "state.json")

    calls: List[Dict[str, Any]] = []
    factory = _make_mock_factory(
        {
            False: lambda req: httpx.Response(200, json={"errcode": 0, "errmsg": "ok"}),
            True: lambda req: pytest.fail("Proxy client should not be called when direct succeeds"),
        },
        calls,
    )
    notifier = WeComNotifier(
        secrets_manager=secrets,
        state_store=store,
        network_info_getter=lambda: {
            "local_url": "http://127.0.0.1:8787",
            "primary_lan_url": "http://192.168.1.50:8787",
        },
        client_factory=factory,
    )

    res = await notifier.notify_provision_success(
        session_name="llm-a100",
        hardware="L4",
        shape="STANDARD",
        requested_hardware="A100",
        requested_high_mem=True,
        actual_high_mem=False,
        fell_back=True,
        acquired_source="created",
        attempt_count=3,
        round_num=2,
        elapsed_seconds=74.2,
    )
    assert res == {"ok": True, "via": "direct", "error": None}
    assert len(calls) == 1
    assert calls[0]["trust_env"] is False
    payload = calls[0]["json"]
    assert payload["msgtype"] == "markdown"
    md = payload["markdown"]["content"]
    assert "llm-a100" in md
    assert "L4" in md
    assert "智能降级" in md
    assert "192.168.1.50:8787" in md
    assert "停止并释放" in md


@pytest.mark.asyncio
async def test_notifier_direct_failure_falls_back_to_proxy_success(tmp_path: Path):
    secrets = SecretsManager(env_file=tmp_path / ".env")
    secrets.update(wecom_webhook_url=FAKE_WEBHOOK)

    calls: List[Dict[str, Any]] = []

    def _direct_fail(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout(f"Timed out connecting to {FAKE_WEBHOOK}")

    factory = _make_mock_factory(
        {
            False: _direct_fail,
            True: lambda req: httpx.Response(200, json={"errcode": 0, "errmsg": "ok"}),
        },
        calls,
    )
    notifier = WeComNotifier(secrets_manager=secrets, client_factory=factory)

    res = await notifier.send_test()
    assert res == {"ok": True, "via": "proxy", "error": None}
    assert [c["trust_env"] for c in calls] == [False, True]
    assert "企微提醒测试成功" in calls[1]["json"]["markdown"]["content"]


@pytest.mark.asyncio
async def test_notifier_wecom_nonzero_errcode_and_secret_redaction_on_total_failure(tmp_path: Path):
    secrets = SecretsManager(env_file=tmp_path / ".env")
    secrets.update(wecom_webhook_url=FAKE_WEBHOOK)

    # 1. WeCom returns errcode != 0 over direct -> fails cleanly, no proxy retry
    calls_err: List[Dict[str, Any]] = []
    factory_err = _make_mock_factory(
        {
            False: lambda req: httpx.Response(
                200, json={"errcode": 93000, "errmsg": f"invalid webhook url {FAKE_WEBHOOK}"}
            ),
            True: lambda req: pytest.fail("Should not retry via proxy on WeCom API errcode != 0"),
        },
        calls_err,
    )
    notifier_err = WeComNotifier(secrets_manager=secrets, client_factory=factory_err)
    res_err = await notifier_err.send_markdown("hello")
    assert res_err["ok"] is False
    assert res_err["via"] == "direct"
    assert "93000" in (res_err["error"] or "")
    assert FAKE_KEY not in (res_err["error"] or "")
    assert FAKE_WEBHOOK not in (res_err["error"] or "")

    # 2. Both direct & proxy raise transport exceptions containing the raw webhook URL
    calls_both: List[Dict[str, Any]] = []

    def _raise_direct(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"Direct failed for {FAKE_WEBHOOK}")

    def _raise_proxy(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Proxy timeout for {FAKE_WEBHOOK}")

    factory_both = _make_mock_factory({False: _raise_direct, True: _raise_proxy}, calls_both)
    notifier_both = WeComNotifier(secrets_manager=secrets, client_factory=factory_both)
    res_both = await notifier_both.send_markdown("hello")
    assert res_both["ok"] is False
    assert res_both["via"] == "proxy"
    assert [c["trust_env"] for c in calls_both] == [False, True]
    assert FAKE_KEY not in (res_both["error"] or "")
    assert FAKE_WEBHOOK not in (res_both["error"] or "")


@pytest.mark.asyncio
async def test_provision_manager_triggers_wecom_and_survives_notifier_error(tmp_path: Path):
    store = StateStore(state_file=tmp_path / "state.json")

    class FakeColab:
        def __init__(self, fail_always: bool = False):
            self.fail_always = fail_always

        async def list_sessions(self) -> List[ColabSession]:
            if self.fail_always:
                return []
            return [
                ColabSession(
                    name="hunt-ok",
                    endpoint="m-s-abc",
                    hardware="L4",
                    shape="STANDARD",
                )
            ]

        async def create_session(self, **kwargs):
            if self.fail_always:
                raise ColabCLIError("503 Service Unavailable: capacity busy", returncode=1)
            return CommandResult(argv=["colab", "new"], returncode=0, stdout="created", stderr="")

        async def get_url(self, session_name: str) -> str:
            return f"https://colab.research.google.com/drive/{session_name}"

    # 1. Success triggers notify_provision_success even if notifier raises!
    broken_notifier = AsyncMock(spec=WeComNotifier)
    broken_notifier.notify_provision_success = AsyncMock(side_effect=RuntimeError("wecom down"))
    broken_notifier.notify_provision_failed = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})

    pm = ProvisionManager(colab_client=FakeColab(fail_always=False), state_store=store, notifier=broken_notifier)
    req = ProvisionRequest(
        session_name="hunt-ok",
        accelerator_type="gpu",
        accelerator="L4",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(auto_retry=False, fallback_accelerators=[]),
    )
    job = await pm.start_job(req)
    final = await pm.wait_for_job(job.job_id)
    assert final.status == "succeeded"
    assert broken_notifier.notify_provision_success.await_count == 1
    kwargs = broken_notifier.notify_provision_success.await_args.kwargs
    assert kwargs["session_name"] == "hunt-ok"
    assert kwargs["hardware"] == "L4"

    # 2. Failed hunt triggers notify_provision_failed
    ok_notifier = AsyncMock(spec=WeComNotifier)
    ok_notifier.notify_provision_success = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})
    ok_notifier.notify_provision_failed = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})

    pm_fail = ProvisionManager(colab_client=FakeColab(fail_always=True), state_store=store, notifier=ok_notifier)
    req_fail = ProvisionRequest(
        session_name="hunt-fail",
        accelerator_type="gpu",
        accelerator="A100",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(auto_retry=False, fallback_accelerators=[]),
    )
    job_f = await pm_fail.start_job(req_fail)
    final_f = await pm_fail.wait_for_job(job_f.job_id)
    assert final_f.status == "failed"
    assert ok_notifier.notify_provision_failed.await_count == 1
    assert ok_notifier.notify_provision_success.await_count == 0


@pytest.mark.asyncio
async def test_deploy_manager_triggers_provision_once_and_deploy_completion_without_breaking(
    tmp_path: Path, monkeypatch
):
    store = StateStore(state_file=tmp_path / "state.json")
    secrets = SecretsManager(env_file=tmp_path / ".env")
    secrets.update(wecom_webhook_url=FAKE_WEBHOOK)

    class FakeColabDeploy:
        def __init__(self, fail_launch: bool = False):
            self.fail_launch = fail_launch
            self.colab_bin = "colab"

        async def list_sessions(self) -> List[ColabSession]:
            return [ColabSession(name="dep-s1", endpoint="m-s-1", hardware="T4", shape="STANDARD")]

        async def create_session(self, **kwargs):
            return CommandResult(argv=["colab", "new"], returncode=0, stdout="ok", stderr="")

        async def get_url(self, session_name: str) -> str:
            return "https://colab.research.google.com/drive/dep-s1"

        async def run_remote_bash(self, session_name: str, script: str, **kwargs):
            if self.fail_launch and ("vllm serve" in script or "nohup" in script):
                raise ColabCLIError("CUDA out of memory", returncode=1, stderr="torch.OutOfMemoryError: CUDA out of memory")
            return CommandResult(argv=["colab", "exec"], returncode=0, stdout="ok", stderr="")

        async def inspect_gpu(self, session_name: str, **kwargs) -> GpuInspectResult:
            return GpuInspectResult(
                session=session_name,
                has_gpu=True,
                devices=[
                    GpuDeviceInfo(
                        name="Tesla T4",
                        memory_total_mb=15360,
                        memory_used_mb=0,
                        memory_free_mb=15000,
                    )
                ],
            )

    class FakeTunnels:
        def active_local_ports(self):
            return set()

        async def start_tunnel(self, session_name: str, local_port: int, remote_port: int, **kwargs):
            return TunnelInfo(
                session_name=session_name,
                local_port=local_port,
                remote_port=remote_port,
                status="connected",
            )

    notifier = AsyncMock(spec=WeComNotifier)
    notifier.notify_provision_success = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})
    notifier.notify_provision_failed = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})
    # Deliberately make deploy notification raise to verify pipeline still succeeds!
    notifier.notify_deploy_result = AsyncMock(side_effect=RuntimeError("transient wecom crash"))

    pm = ProvisionManager(colab_client=FakeColabDeploy(), state_store=store, notifier=notifier)
    dm = DeployManager(
        colab_client=FakeColabDeploy(),
        tunnel_manager=FakeTunnels(),
        state_store=store,
        secrets_manager=secrets,
        provision_manager=pm,
        notifier=notifier,
    )
    monkeypatch.setattr(dm, "_verify_local_models", AsyncMock(return_value=["Qwen/Qwen2.5-7B-Instruct"]))

    req = DeployRequest(
        mode="provision_and_deploy",
        session_name="dep-s1",
        accelerator_type="gpu",
        accelerator="T4",
        confirm_billing=True,
        acquire_policy=AcquirePolicy(auto_retry=False, fallback_accelerators=[]),
        config=DeployConfig(engine="vllm", model_id="Qwen/Qwen2.5-7B-Instruct"),
    )
    snap = await dm.start_deploy(req)
    await dm._jobs[snap.job_id].task
    final_snap = dm.get_job(snap.job_id)
    assert final_snap is not None
    assert final_snap.status == "succeeded"

    # Provision alert fires ONCE, deploy alert fires ONCE (no duplicates!)
    assert notifier.notify_provision_success.await_count == 1
    assert notifier.notify_deploy_result.await_count == 1
    dep_kwargs = notifier.notify_deploy_result.await_args.kwargs
    assert dep_kwargs["succeeded"] is True
    assert dep_kwargs["session_name"] == "dep-s1"
    assert "Tesla T4" in dep_kwargs["gpu_label"]

    # Now test deployment failure notification
    notifier_fail = AsyncMock(spec=WeComNotifier)
    notifier_fail.notify_provision_success = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})
    notifier_fail.notify_provision_failed = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})
    notifier_fail.notify_deploy_result = AsyncMock(return_value={"ok": True, "via": "direct", "error": None})

    dm_fail = DeployManager(
        colab_client=FakeColabDeploy(fail_launch=True),
        tunnel_manager=FakeTunnels(),
        state_store=store,
        secrets_manager=secrets,
        notifier=notifier_fail,
    )
    req_exist = DeployRequest(
        mode="existing",
        session_name="dep-s1",
        config=DeployConfig(engine="vllm", model_id="Qwen/Qwen2.5-7B-Instruct"),
    )
    snap2 = await dm_fail.start_deploy(req_exist)
    await dm_fail._jobs[snap2.job_id].task
    final2 = dm_fail.get_job(snap2.job_id)
    assert final2 is not None
    assert final2.status == "failed"
    assert notifier_fail.notify_deploy_result.await_count == 1
    fail_kwargs = notifier_fail.notify_deploy_result.await_args.kwargs
    assert fail_kwargs["succeeded"] is False
    assert "CUDA OOM" in (fail_kwargs["error_summary"] or "")


@pytest.mark.asyncio
async def test_settings_and_notification_test_and_direct_session_api(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("WECOM_WEBHOOK_URL", raising=False)
    store = StateStore(state_file=tmp_path / "state.json")
    secrets = SecretsManager(env_file=tmp_path / ".env")

    calls: List[Dict[str, Any]] = []
    factory = _make_mock_factory(
        {
            False: lambda req: httpx.Response(200, json={"errcode": 0, "errmsg": "ok"}),
            True: lambda req: httpx.Response(200, json={"errcode": 0, "errmsg": "ok"}),
        },
        calls,
    )
    notifier = WeComNotifier(
        secrets_manager=secrets,
        state_store=store,
        network_info_getter=lambda: {
            "local_url": "http://127.0.0.1:18787",
            "primary_lan_url": "http://192.168.1.99:18787",
        },
        client_factory=factory,
    )

    class FakeColabAPI:
        colab_bin = "colab"

        async def create_session(self, **kwargs):
            return CommandResult(argv=["colab", "new"], returncode=0, stdout="ok", stderr="")

        async def get_url(self, session_name: str) -> str:
            return f"https://colab.research.google.com/drive/{session_name}"

    app = create_app(
        colab_client=FakeColabAPI(),
        state_store=store,
        secrets_manager=secrets,
        notifier=notifier,
        bind_host="0.0.0.0",
        bind_port=18787,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        # 1. Initial GET /api/settings
        r0 = await ac.get("/api/settings")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["wecom_webhook_configured"] is False
        assert d0["wecom_webhook_masked"] is None
        assert d0["notify_on_provision_success"] is True
        assert d0["notify_on_deploy_complete"] is True
        assert d0["notify_on_provision_failed"] is True

        # 2. Test notification before webhook configured -> skipped
        rt0 = await ac.post("/api/notifications/test")
        assert rt0.status_code == 200
        assert rt0.json()["ok"] is False
        assert rt0.json()["via"] == "skipped"

        # 3. POST /api/settings rejects invalid non-http URL
        r_bad = await ac.post("/api/settings", json={"wecom_webhook_url": "not-a-url"})
        assert r_bad.status_code == 422

        # 4. POST /api/settings saves webhook + toggles and returns masked URL only
        r1 = await ac.post(
            "/api/settings",
            json={
                "wecom_webhook_url": FAKE_WEBHOOK,
                "notify_on_provision_success": True,
                "notify_on_deploy_complete": False,
                "notify_on_provision_failed": True,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["wecom_webhook_configured"] is True
        assert d1["wecom_webhook_masked"] == "https://qyapi.weixin.qq.com/...key=****cb34"
        assert d1["notify_on_deploy_complete"] is False
        assert FAKE_KEY not in r1.text
        assert FAKE_WEBHOOK not in r1.text

        # 5. POST /api/notifications/test succeeds via direct
        rt1 = await ac.post("/api/notifications/test")
        assert rt1.status_code == 200
        dt1 = rt1.json()
        assert dt1["ok"] is True
        assert dt1["via"] == "direct"
        assert FAKE_KEY not in rt1.text
        assert len(calls) == 1

        # 6. Direct POST /api/colab/sessions (without acquire_policy) triggers provision alert
        rs = await ac.post(
            "/api/colab/sessions",
            json={
                "session_name": "direct-t4",
                "accelerator_type": "gpu",
                "accelerator": "T4",
                "confirm_billing": True,
            },
        )
        assert rs.status_code == 200
        assert len(calls) == 2
        assert "direct-t4" in calls[1]["json"]["markdown"]["content"]

        # 7. Disabling notify_on_provision_success skips sending on next direct session
        await ac.put("/api/settings", json={"notify_on_provision_success": False})
        rs2 = await ac.post(
            "/api/colab/sessions",
            json={
                "session_name": "direct-t4-quiet",
                "accelerator_type": "gpu",
                "accelerator": "T4",
                "confirm_billing": True,
            },
        )
        assert rs2.status_code == 200
        assert len(calls) == 2  # skipped because toggle is False!
