"""Regression tests for deploy failure root-cause diagnostics and log tail reporting."""

from __future__ import annotations

import asyncio
from typing import Callable, List, Optional

import pytest

from backend.catalog import MODEL_PRESETS
from backend.colab_cli import ColabCLIError, CommandResult
from backend.config import SecretsManager
from backend.deploy_manager import DeployManager, summarize_deploy_error
from backend.models import ColabSession, DeployConfig, DeployRequest, GpuDeviceInfo, GpuInspectResult
from backend.state_store import StateStore
from tests.test_api_proxy import FakeTunnelManager


def test_summarize_deploy_error_extracts_cuda_oom_over_banner_and_wrapper():
    startup_stdout = "\n".join(
        [
            "[workbench] Waiting for OpenAI API at http://127.0.0.1:8000/v1/models (timeout: 900s)...",
            "(APIServer pid=1589) INFO 12-09 15:51:52 [startup.py:38]   vLLM version 0.35.0",
            "(EngineCore pid=1857) INFO loading weights...",
        ]
    )
    crash_stderr = "\n".join(
        [
            "bash: warning: setlocale: LC_ALL: cannot change locale (zh_CN.UTF-8)",
            "[workbench] ERROR: Model server process (PID=1589) exited prematurely!",
            "=== Key Error Lines from /tmp/colab_wb_server.log ===",
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1002.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 423.81 MiB is free.",
            "=== Last 120 lines of /tmp/colab_wb_server.log ===",
            "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}",
        ]
    )
    exc = ColabCLIError(
        startup_stdout + "\n" + crash_stderr,
        returncode=1,
        stdout=startup_stdout,
        stderr=crash_stderr,
    )

    detail, error = summarize_deploy_error(
        exc,
        "wait_remote_ready",
        model_id="NousResearch/Hermes-3-Llama-3.1-8B",
        gpu_label="T4",
        engine="vllm",
    )

    assert "Waiting for OpenAI API" not in detail
    assert "CUDA OOM" in detail
    assert "CUDA OOM" in error
    assert "1002.00 MiB" in error
    assert "Ollama" in error


def test_summarize_deploy_error_covers_auth_bfloat16_timeout_and_generic():
    # 1. Gated HF repo / 401
    exc_auth = ColabCLIError(
        "failed",
        returncode=1,
        stderr="huggingface_hub.errors.GatedRepoError: 401 Client Error: Unauthorized for url",
    )
    detail, error = summarize_deploy_error(exc_auth, "wait_remote_ready", model_id="meta-llama/Llama-3.1-8B")
    assert "HF_TOKEN" in detail
    assert "401 Client Error" in error

    # 2. bfloat16 on T4
    exc_bf16 = ColabCLIError(
        "failed",
        returncode=1,
        stderr="ValueError: Bfloat16 is only supported on GPUs with compute capability of at least 8.0",
    )
    detail, error = summarize_deploy_error(exc_bf16, "wait_remote_ready")
    assert "half" in detail
    assert "compute capability" in error

    # 3. Timeout with progress hint
    exc_timeout = ColabCLIError(
        "timeout",
        returncode=1,
        stdout="[workbench] Still waiting (885s / 900s)... latest: Downloading model-00003-of-00004.safetensors 72%",
        stderr="[workbench] ERROR: Timed out waiting for http://127.0.0.1:8000/v1/models after 900s.",
    )
    detail, error = summarize_deploy_error(exc_timeout, "wait_remote_ready")
    assert "超时" in detail
    assert "72%" in error

    # 4. Generic stderr error skips locale warning and outer wrapper
    exc_generic = ColabCLIError(
        "failed",
        returncode=1,
        stdout="[workbench] Waiting for OpenAI API at http://127.0.0.1:8000/v1/models",
        stderr="\n".join(
            [
                "bash: warning: setlocale: LC_ALL: cannot change locale (zh_CN.UTF-8)",
                "ValueError: Model architecture FooBarForCausalLM is not supported by vLLM",
                "RuntimeError: Engine core initialization failed. See root cause above.",
            ]
        ),
    )
    detail, error = summarize_deploy_error(exc_generic, "wait_remote_ready")
    assert "FooBarForCausalLM" in detail
    assert "setlocale" not in detail


class _OomFailingColabClient:
    """Mock ColabCLIClient whose wait_remote_ready fails without stderr diagnostics, triggering auto-tail fetch."""

    colab_bin = "colab"

    def __init__(self) -> None:
        self.tail_fetched = False

    async def list_sessions(self) -> List[ColabSession]:
        return [
            ColabSession(
                name="web-t4-vek4",
                endpoint="gpu-t4-s-usw4b1-test",
                hardware="T4",
                shape="Standard",
                variant="GPU",
                status="IDLE",
            )
        ]

    async def get_url(self, session: str) -> Optional[str]:
        return "https://colab.research.google.com/test"

    async def inspect_gpu(self, session: str, *, force: bool = False, identity: Optional[str] = None) -> GpuInspectResult:
        return GpuInspectResult(
            session=session,
            has_gpu=True,
            devices=[
                GpuDeviceInfo(
                    name="Tesla T4",
                    memory_total_mb=15360,
                    memory_used_mb=0,
                    memory_free_mb=14913,
                )
            ],
        )

    async def run_remote_bash(
        self,
        session: str,
        script: str,
        *,
        force: bool = False,
        identity: Optional[str] = None,
        timeout: Optional[float] = 900.0,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> CommandResult:
        if "Waiting for OpenAI API" in script:
            if on_line:
                on_line("[workbench] Waiting for OpenAI API at http://127.0.0.1:8000/v1/models (timeout: 900s)...")
            # Simulate SSH drop / generic non-zero exit without stderr tail
            raise ColabCLIError(
                "[workbench] Waiting for OpenAI API at http://127.0.0.1:8000/v1/models",
                returncode=1,
                stdout="[workbench] Waiting for OpenAI API at http://127.0.0.1:8000/v1/models",
                stderr="",
            )
        if "tail -n 80 /tmp/colab_wb_server.log" in script:
            self.tail_fetched = True
            return CommandResult(
                argv=["colab", "ssh"],
                returncode=0,
                stdout=(
                    "[workbench] Remote server PID=1589 has EXITED.\n"
                    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1002.00 MiB. "
                    "GPU 0 has a total capacity of 14.56 GiB of which 423.81 MiB is free.\n"
                ),
                stderr="",
            )
        return CommandResult(argv=["colab", "ssh"], returncode=0, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_deploy_pipeline_auto_fetches_remote_log_tail_and_reports_oom(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = _OomFailingColabClient()
    deployer = DeployManager(
        colab_client=colab,  # type: ignore[arg-type]
        tunnel_manager=FakeTunnelManager(),
        state_store=store,
        secrets_manager=secrets,
    )

    req = DeployRequest(
        mode="existing",
        session_name="web-t4-vek4",
        config=DeployConfig(
            engine="vllm",
            model_id="NousResearch/Hermes-3-Llama-3.1-8B",
            dtype="half",
            max_model_len=16384,
        ),
    )
    snap = await deployer.start_deploy(req)
    job = deployer._jobs[snap.job_id]
    assert job.task is not None
    await asyncio.wait_for(job.task, timeout=10.0)

    final = deployer.get_job(snap.job_id)
    assert final is not None
    assert final.status == "failed"
    assert colab.tail_fetched is True

    # VRAM warning should have been emitted during inspect_gpu for T4 (15 GB) vs 18 GB preset
    assert any("显存提示" in line for line in final.logs)

    # wait_remote_ready step detail and job error must surface CUDA OOM cleanly, NOT startup stdout!
    wait_step = next(st for st in final.steps if st.key == "wait_remote_ready")
    assert wait_step.status == "failed"
    assert "CUDA OOM" in wait_step.detail
    assert "Waiting for OpenAI API" not in wait_step.detail
    assert final.error is not None
    assert "CUDA OOM" in final.error
    assert "1002.00 MiB" in final.error


def test_catalog_prevents_t4_fp16_oom_trap_and_offers_hermes_gguf():
    by_id = {p["id"]: p for p in MODEL_PRESETS}

    hermes_vllm = by_id["vllm-hermes-3-llama-3.1-8b"]
    assert hermes_vllm["recommended_gpu"] == "L4"
    assert "T4" not in hermes_vllm["recommended_gpus"]
    assert hermes_vllm["vram_gb"] >= 18

    hermes_gguf = by_id["ollama-hermes-3-llama-3.1-8b-gguf"]
    assert hermes_gguf["engine"] == "ollama"
    assert hermes_gguf["recommended_gpu"] == "T4"
    assert hermes_gguf["vram_gb"] <= 6.5
    assert hermes_gguf["model_id"] == "hermes3:8b"
    assert "Tool Calling" in hermes_gguf["name"]

    qwen_std = by_id["vllm-qwen2.5-7b-standard"]
    assert qwen_std["recommended_gpu"] == "L4"
    assert "T4" not in qwen_std["recommended_gpus"]


def test_summarize_deploy_error_ollama_tag_and_sharded_not_hijacked_by_install_warning():
    # Exact failure pattern from real Colab Ollama deploy:
    # step 3 printed benign `Warning: could not connect to a running Ollama instance`,
    # step 4 failed with HTTP 400 tag unavailable.
    logs = [
        "[workbench] Installing Ollama...",
        "[workbench] Ollama installed: Warning: could not connect to a running Ollama instance",
        "[workbench] Pulling Ollama model: hf.co/huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF:Q4_K_M ...",
        '\x1b[?2026h\x1b[?25lpulling manifest \x1b[?25h\x1b[?2026l',
        'Error: pull model manifest: 400: {"error":"The specified tag is not available in the repository. Please use another tag or \\"latest\\""}',
    ]
    exc = ColabCLIError(
        "Command failed with exit code 1",
        returncode=1,
        stdout="\n".join(logs[2:]),
        stderr="",
    )

    detail, error = summarize_deploy_error(
        exc,
        "start_server",
        logs=logs,
        model_id="hf.co/huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF:Q4_K_M",
        gpu_label="A100",
        engine="ollama",
    )
    assert "Warning: could not connect" not in detail
    assert "Warning: could not connect" not in error
    assert "量化标签不存在" in detail
    assert "The specified tag is not available" in error

    # Sharded GGUF error should produce clear sharded-GGUF diagnostic
    exc_sharded = ColabCLIError(
        "failed",
        returncode=1,
        stderr='Error: pull model manifest: 400: {"error":"This tag is a sharded GGUF. Ollama does not yet support pulling sharded GGUF via the registry"}',
    )
    detail2, error2 = summarize_deploy_error(
        exc_sharded,
        "start_server",
        model_id="hf.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:Q4_K_M",
        engine="ollama",
    )
    assert "分片 GGUF" in detail2
    assert "sharded GGUF" in error2
