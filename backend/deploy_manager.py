"""Async one-click LLM deployment pipeline manager with SSE log streaming."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

import httpx

from backend.catalog import MODEL_PRESETS
from backend.colab_cli import ColabCLIClient, ColabCLIError, generate_session_name
from backend.config import SecretsManager
from backend.models import (
    AcquirePolicy,
    DeployJobSnapshot,
    DeploymentRecord,
    DeployRequest,
    PipelineStepStatus,
    ProvisionJobSnapshot,
    ProvisionRequest,
    utc_now_iso,
)
from backend.notifier import WeComNotifier
from backend.provision_manager import ProvisionManager, build_candidate_plan
from backend.scripts import (
    generate_gpu_inspect_script,
    generate_ollama_install_script,
    generate_ollama_launch_script,
    generate_remote_ready_script,
    generate_secret_env_script,
    generate_tail_server_log_script,
    generate_vllm_install_script,
    generate_vllm_launch_script,
    redact_secrets,
)
from backend.state_store import StateStore
from backend.tunnel_manager import TunnelManager

PIPELINE_STEPS_TEMPLATE = [
    ("provision", "1. 准备 Colab 运行时"),
    ("inspect_gpu", "2. 检查 GPU 与环境 (nvidia-smi)"),
    ("install_engine", "3. 安装推理引擎"),
    ("start_server", "4. 下载并启动模型服务"),
    ("wait_remote_ready", "5. 等待远端 /v1/models 就绪"),
    ("open_tunnel", "6. 建立本地 SSH 隧道"),
    ("verify_local", "7. 验证本地 API 健康状态"),
]


# Real usable Colab GPU VRAM (accounting for hardware total vs driver/CUDA overhead):
# T4: 15360 MiB (~14.5 GiB usable), L4: 23034 MiB (~22.5 GiB), A100-40GB: ~39.5 GiB, H100: ~79 GiB
_GPU_VRAM_ESTIMATE_GB: Dict[str, float] = {
    "T4": 14.5,
    "L4": 22.5,
    "G4": 22.5,
    "A100": 39.5,
    "H100": 79.0,
}


def _find_preset_vram_gb(model_id: str) -> Optional[float]:
    target = (model_id or "").strip().lower()
    if not target:
        return None
    for preset in MODEL_PRESETS:
        if str(preset.get("model_id") or "").strip().lower() == target:
            vram = preset.get("vram_gb")
            if isinstance(vram, (int, float)):
                return float(vram)
    return None


_OOM_PATTERNS = re.compile(
    r"(torch\.OutOfMemoryError|CUDA out of memory|memory allocation failed with OOM"
    r"|No available memory for the cache blocks"
    r"|Free memory on device .* is less than desired"
    r"|exceeds available KV cache memory)",
    re.IGNORECASE,
)
_HF_AUTH_PATTERNS = re.compile(
    r"(GatedRepoError|401 Client Error|403 Client Error|Access to model .* is restricted"
    r"|Cannot access gated repo|Invalid user token)",
    re.IGNORECASE,
)
_OLLAMA_SHARDED_GGUF_PATTERNS = re.compile(
    r"(This tag is a sharded GGUF|does not yet support pulling sharded GGUF)",
    re.IGNORECASE,
)
_OLLAMA_TAG_PATTERNS = re.compile(
    r"(The specified tag is not available in the repository|not a valid quantization scheme)",
    re.IGNORECASE,
)
_OLLAMA_PULL_ERROR_PATTERNS = re.compile(
    r"(Error:\s*pull model manifest:|Error:\s*file does not exist)",
    re.IGNORECASE,
)
_HF_NOT_FOUND_OR_NET_PATTERNS = re.compile(
    r"(RepositoryNotFoundError|404 Client Error|LocalEntryNotFoundError|EntryNotFoundError"
    r"|MaxRetryError|ReadTimeoutError|Failed to resolve|Could not connect to(?! a running Ollama instance))",
    re.IGNORECASE,
)
_BFLOAT16_PATTERNS = re.compile(
    r"(Bfloat16 is only supported on GPUs with compute capability|bfloat16.*compute capability)",
    re.IGNORECASE,
)
_IMPORT_OR_CLI_PATTERNS = re.compile(
    r"(ModuleNotFoundError:|ImportError:|unrecognized arguments:|error: argument "
    r"|quantization method .* is not supported|ValidationError:)",
    re.IGNORECASE,
)
_TIMEOUT_PATTERNS = re.compile(
    r"(Timed out waiting for|Command timed out after)",
    re.IGNORECASE,
)
_NOISE_LINE_PATTERNS = re.compile(
    r"^(bash: warning: setlocale|=== .* ===$|Traceback \(most recent call last\):|\s*File \"|\s*[~^]+$"
    r"|\[workbench\] Ollama (?:already )?installed:|Warning:\s*could not connect to a running Ollama instance)",
    re.IGNORECASE,
)
_GENERIC_VLLM_WRAPPER_RE = re.compile(
    r"RuntimeError:\s*Engine core initialization failed\.\s*See root cause above",
    re.IGNORECASE,
)
_PYTHON_EXC_LINE_RE = re.compile(
    r"(?:^|\]\s*)(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):\s*.+"
)


def _strip_ansi_and_cr(line: str) -> str:
    cleaned = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line or "")
    if "\r" in cleaned:
        parts = [p.strip() for p in cleaned.split("\r") if p.strip()]
        cleaned = parts[-1] if parts else ""
    return cleaned.strip()


def _find_matching_line(lines: Sequence[str], pattern: re.Pattern[str]) -> Optional[str]:
    for raw in reversed(lines):
        line = _strip_ansi_and_cr(raw)
        if line and pattern.search(line):
            return line
    return None


def summarize_deploy_error(
    exc: Exception,
    step: str,
    *,
    logs: Sequence[str] = (),
    extra_tail: str = "",
    model_id: str = "",
    gpu_label: Optional[str] = None,
    engine: str = "",
) -> Tuple[str, str]:
    """Extract an actionable (step_detail, concise_error) pair from a deployment failure.

    Prioritizes root-cause exceptions from stderr / remote server logs rather than
    truncating the beginning of stdout startup banners.
    """
    stderr_lines: List[str] = []
    stdout_lines: List[str] = []
    if isinstance(exc, ColabCLIError):
        stderr_lines = exc.stderr.splitlines() if exc.stderr else []
        stdout_lines = exc.stdout.splitlines() if exc.stdout else []
    extra_lines = extra_tail.splitlines() if extra_tail else []
    raw_exc_lines = str(exc).splitlines() if str(exc) else []

    # Candidate lines ordered so most relevant diagnostic sources are searched last (reversed scan)
    all_lines: List[str] = list(logs[-160:]) + stdout_lines[-120:] + raw_exc_lines[-120:] + stderr_lines[-160:] + extra_lines[-160:]
    gpu_desc = gpu_label or "当前 GPU"
    model_desc = model_id or "当前模型"

    # 1. CUDA Out of Memory
    oom_line = _find_matching_line(all_lines, _OOM_PATTERNS)
    if oom_line:
        short = f"显存不足 (CUDA OOM)：{gpu_desc} 装不下 {model_desc}，请改用 Ollama 4-bit GGUF、AWQ 量化或换 L4/A100"
        full = (
            f"显存不足 (CUDA OOM)：{gpu_desc} 显存不足以加载 `{model_desc}`。"
            f"建议：在 T4 15GB 上改用 Ollama GGUF 4-bit 预设，或换用 L4 24GB / A100，或降低 max_model_len / 启用量化。\n"
            f"根因日志: {oom_line[:400]}"
        )
        return short[:220], full

    # 2. HuggingFace Gated / Auth
    auth_line = _find_matching_line(all_lines, _HF_AUTH_PATTERNS)
    if auth_line:
        short = f"HuggingFace 权限受限 (401/403/Gated)：请在「设置」配置 HF_TOKEN 并同意模型协议"
        full = f"{short}\n根因日志: {auth_line[:400]}"
        return short[:220], full

    # 2b. Ollama sharded GGUF unsupported by HF registry
    sharded_line = _find_matching_line(all_lines, _OLLAMA_SHARDED_GGUF_PATTERNS)
    if sharded_line:
        short = f"Ollama 不支持拉取分片 GGUF（{model_desc}），请改用单文件 GGUF 仓库或精选预设"
        full = (
            f"Ollama 拉取失败：`{model_desc}` 的目标量化为分片 GGUF（sharded GGUF），Ollama 注册表暂不支持直接拉取。"
            f"请改用单文件 GGUF 仓库（或工作台已验证的精选预设）。\n"
            f"根因日志: {sharded_line[:400]}"
        )
        return short[:220], full

    # 2c. Ollama invalid / unavailable HF GGUF quantization tag
    ollama_tag_line = _find_matching_line(all_lines, _OLLAMA_TAG_PATTERNS)
    if ollama_tag_line:
        short = f"Ollama 量化标签不存在（{model_desc}），请改用仓库实际存在的量化标签、去掉 :tag 或选用精选预设"
        full = (
            f"Ollama 拉取失败：仓库中不存在 `{model_desc}` 指定的量化标签（例如部分仓库无 `:Q4_K_M` 或为非标准命名）。"
            f"建议改用仓库实际存在的单文件量化标签、改为 `:latest`，或直接选用工作台已验证的精选预设。\n"
            f"根因日志: {ollama_tag_line[:400]}"
        )
        return short[:220], full

    # 2d. Other Ollama manifest pull failures
    ollama_pull_line = _find_matching_line(all_lines, _OLLAMA_PULL_ERROR_PATTERNS)
    if ollama_pull_line:
        short = f"Ollama 拉取模型失败：{ollama_pull_line[:160]}"
        full = f"Ollama 拉取模型 `{model_desc}` 失败，请检查模型名 / 量化标签是否有效及网络连通性。\n根因日志: {ollama_pull_line[:400]}"
        return short[:220], full

    # 3. Model not found / network failure
    net_line = _find_matching_line(all_lines, _HF_NOT_FOUND_OR_NET_PATTERNS)
    if net_line:
        short = f"模型下载或仓库访问失败：{net_line[:160]}"
        full = f"模型下载或 HuggingFace 仓库访问失败，请检查 Model ID 拼写、网络或 HF_ENDPOINT 镜像配置。\n根因日志: {net_line[:400]}"
        return short[:220], full

    # 4. bfloat16 / compute capability mismatch
    bf16_line = _find_matching_line(all_lines, _BFLOAT16_PATTERNS)
    if bf16_line:
        short = "GPU 不支持 bfloat16（如 T4 sm_75），请将 vLLM dtype 设为 half"
        full = f"{short}\n根因日志: {bf16_line[:400]}"
        return short[:220], full

    # 5. Missing package / CLI flags / quantization error
    cli_line = _find_matching_line(all_lines, _IMPORT_OR_CLI_PATTERNS)
    if cli_line:
        short = f"{engine or '服务'}启动参数或依赖异常：{cli_line[:160]}"
        full = f"推理服务启动失败（依赖缺失或参数不兼容）。\n根因日志: {cli_line[:400]}"
        return short[:220], full

    # 6. Timeout
    timeout_line = _find_matching_line(all_lines, _TIMEOUT_PATTERNS)
    if timeout_line:
        progress_hint = ""
        for raw in reversed(list(logs[-40:]) + stdout_lines + stderr_lines + extra_lines):
            line = _strip_ansi_and_cr(raw)
            if not line or _NOISE_LINE_PATTERNS.search(line) or _TIMEOUT_PATTERNS.search(line):
                continue
            if line.startswith("[workbench] ERROR:"):
                continue
            progress_hint = line[:220]
            break
        short = f"等待就绪超时：{timeout_line[:160]}"
        full = f"{timeout_line}" + (f"\n最后状态: {progress_hint}" if progress_hint else "")
        return short[:220], full

    # 7. Specific Python exception line (skipping generic vLLM wrapper when a real cause exists)
    specific_exc: Optional[str] = None
    wrapper_exc: Optional[str] = None
    for raw in reversed(all_lines):
        line = _strip_ansi_and_cr(raw)
        if not line or _NOISE_LINE_PATTERNS.search(line):
            continue
        if _PYTHON_EXC_LINE_RE.search(line):
            if _GENERIC_VLLM_WRAPPER_RE.search(line):
                wrapper_exc = wrapper_exc or line
            else:
                specific_exc = line
                break
    chosen = specific_exc or wrapper_exc
    if chosen:
        short = chosen[:220]
        return short, chosen[:600]

    # 8. Prefer meaningful stderr / workbench ERROR line over startup stdout
    priority_sources = extra_lines + stderr_lines + raw_exc_lines
    for raw in reversed(priority_sources):
        line = _strip_ansi_and_cr(raw)
        if not line or _NOISE_LINE_PATTERNS.search(line):
            continue
        if line.startswith("[workbench] Waiting for OpenAI API"):
            continue
        return line[:220], line[:600]

    fallback = _strip_ansi_and_cr(str(exc)) or f"Step '{step}' failed"
    return fallback[:220], fallback[:600]


@dataclass
class _DeployJob:
    snapshot: DeployJobSnapshot
    subscribers: List[asyncio.Queue[Dict[str, Any]]] = field(default_factory=list)
    task: Optional[asyncio.Task[None]] = None
    provision_job_id: Optional[str] = None


class DeployManager:
    """Orchestrates end-to-end model deployments on Colab and streams live SSE events."""

    def __init__(
        self,
        *,
        colab_client: ColabCLIClient,
        tunnel_manager: TunnelManager,
        state_store: StateStore,
        secrets_manager: SecretsManager,
        provision_manager: Optional[ProvisionManager] = None,
        notifier: Optional[WeComNotifier] = None,
    ) -> None:
        self.colab = colab_client
        self.tunnels = tunnel_manager
        self.state = state_store
        self.secrets = secrets_manager
        self.notifier = notifier
        self.provisioner = provision_manager or ProvisionManager(
            colab_client=colab_client,
            state_store=state_store,
            notifier=notifier,
        )
        self._jobs: Dict[str, _DeployJob] = {}

    def list_jobs(self) -> List[DeployJobSnapshot]:
        return [
            j.snapshot.model_copy(deep=True)
            for j in sorted(self._jobs.values(), key=lambda x: x.snapshot.created_at, reverse=True)
        ]

    def get_job(self, job_id: str) -> Optional[DeployJobSnapshot]:
        job = self._jobs.get(job_id)
        return job.snapshot.model_copy(deep=True) if job else None

    def _emit(self, job: _DeployJob, event_type: str, payload: Dict[str, Any]) -> None:
        msg = {"type": event_type, "data": payload}
        for q in list(job.subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def _log(self, job: _DeployJob, text: str) -> None:
        safe = redact_secrets(text, self.secrets.active_secret_values())
        job.snapshot.logs.append(safe)
        if len(job.snapshot.logs) > 2000:
            job.snapshot.logs = job.snapshot.logs[-2000:]
        self._emit(job, "log", {"line": safe})

    def _set_step(self, job: _DeployJob, key: str, status: str, detail: str = "") -> None:
        for step in job.snapshot.steps:
            if step.key == key:
                step.status = status  # type: ignore[assignment]
                if detail:
                    step.detail = detail
                break
        self._emit(job, "snapshot", job.snapshot.model_dump())

    async def start_deploy(self, req: DeployRequest) -> DeployJobSnapshot:
        requested_gpu: Optional[str] = None
        if req.mode == "provision_and_deploy":
            if not req.confirm_billing:
                raise ValueError("Creating a new Colab runtime requires confirm_billing=True.")
            # Validate accelerator & fallback policy upfront so API returns 400 cleanly
            policy = req.acquire_policy or AcquirePolicy()
            candidates = build_candidate_plan(
                accelerator_type=req.accelerator_type,
                accelerator=req.accelerator,
                high_mem=req.high_mem,
                policy=policy,
            )
            requested_gpu = candidates[0].hardware_key

        session_name = (req.session_name or "").strip()
        adopt_endpoint = (req.adopt_endpoint or "").strip() or None
        if req.mode == "existing":
            if not session_name and not adopt_endpoint:
                raise ValueError("session_name or adopt_endpoint is required when deploying to an existing session.")
        else:
            session_name = session_name or generate_session_name("llm")

        display_session = session_name or adopt_endpoint or ""
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        remote_port = req.config.effective_remote_port()
        existing_dep = self.state.get_deployment(display_session) if display_session else None
        preferred_local = req.config.local_port or (existing_dep.local_port if existing_dep else None)
        local_port = self.state.allocate_local_port(
            preferred=preferred_local,
            exclude_ports=self.tunnels.active_local_ports(),
        )

        steps: List[PipelineStepStatus] = []
        if req.mode == "existing" and adopt_endpoint:
            steps.append(PipelineStepStatus(key="adopt", label="0. 接管网页端实例", status="pending"))
        steps.extend(PipelineStepStatus(key=k, label=lbl, status="pending") for k, lbl in PIPELINE_STEPS_TEMPLATE)

        snapshot = DeployJobSnapshot(
            job_id=job_id,
            session_name=display_session,
            mode=req.mode,
            engine=req.config.engine,
            model_id=req.config.model_id,
            status="running",
            steps=steps,
            local_port=local_port,
            remote_port=remote_port,
            requested_gpu=requested_gpu,
        )
        job = _DeployJob(snapshot=snapshot)
        self._jobs[job_id] = job
        job.task = asyncio.create_task(
            self._run_pipeline(job, req, session_name, local_port, remote_port, adopt_endpoint=adopt_endpoint)
        )
        return snapshot.model_copy(deep=True)

    async def cancel_job(self, job_id: str) -> Optional[DeployJobSnapshot]:
        job = self._jobs.get(job_id)
        if not job:
            return None
        if job.provision_job_id:
            try:
                await self.provisioner.cancel_job(job.provision_job_id)
            except Exception:
                pass
        if job.task and not job.task.done():
            job.task.cancel()
        job.snapshot.status = "cancelled"
        job.snapshot.finished_at = utc_now_iso()
        self._log(job, "[workbench] Deployment cancelled by user.")
        self._emit(job, "done", job.snapshot.model_dump())
        return job.snapshot.model_copy(deep=True)

    async def subscribe(self, job_id: str) -> AsyncIterator[str]:
        job = self._jobs.get(job_id)
        if not job:
            yield f"event: error\ndata: {json.dumps({'error': 'Job not found'})}\n\n"
            return

        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=500)
        job.subscribers.append(q)
        try:
            # Send full current snapshot on connect so reconnects get full history
            yield f"event: snapshot\ndata: {json.dumps(job.snapshot.model_dump(), ensure_ascii=False)}\n\n"
            if job.snapshot.status in ("succeeded", "failed", "cancelled"):
                yield f"event: done\ndata: {json.dumps(job.snapshot.model_dump(), ensure_ascii=False)}\n\n"
                return

            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                    if msg["type"] == "done":
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)

    async def _run_pipeline(
        self,
        job: _DeployJob,
        req: DeployRequest,
        session_name: str,
        local_port: int,
        remote_port: int,
        *,
        adopt_endpoint: Optional[str] = None,
    ) -> None:
        identity = self.secrets.get_ssh_identity()
        effective_config = req.config.model_copy(deep=True)
        force_ssh = effective_config.force_ssh
        on_line = lambda line: self._log(job, line)
        current_step = "adopt" if (req.mode == "existing" and adopt_endpoint) else "provision"
        step_log_offset = 0
        requested_gpu: Optional[str] = job.snapshot.requested_gpu
        actual_gpu: Optional[str] = None
        t4_adapted = False

        def _maybe_adapt_for_t4(gpu_label: Optional[str], device_names: Optional[List[str]] = None) -> None:
            nonlocal t4_adapted
            if t4_adapted or effective_config.engine != "vllm":
                return
            is_t4 = (gpu_label or "").strip().upper() == "T4" or any(
                "T4" in (d or "").upper() for d in (device_names or [])
            )
            if not is_t4:
                return
            raw_dtype = (effective_config.dtype or "").strip().lower()
            if raw_dtype in ("", "bfloat16", "auto"):
                effective_config.dtype = "half"
                t4_adapted = True
                self._log(
                    job,
                    "[workbench] 检测到实际获取到 T4，已自动将 vLLM dtype 调整为 half 以兼容 sm_75",
                )

        async def _adopt_web_runtime(endpoint_to_adopt: str, preferred_name: Optional[str]) -> str:
            nonlocal current_step
            if not any(st.key == "adopt" for st in job.snapshot.steps):
                job.snapshot.steps.insert(
                    0,
                    PipelineStepStatus(key="adopt", label="0. 接管网页端实例", status="pending"),
                )
            current_step = "adopt"
            self._set_step(job, "adopt", "running", f"接管 {endpoint_to_adopt}")
            self._log(job, f"[workbench] 接管网页端实例 '{endpoint_to_adopt}' 到本地 google-colab-cli 会话库...")
            adopted = await self.colab.adopt_session(endpoint_to_adopt, name=preferred_name or None)
            adopted_name = adopted["name"]
            job.snapshot.session_name = adopted_name
            self.state.record_adopted_session(
                session_name=adopted_name,
                endpoint=adopted["endpoint"],
                hardware=adopted.get("hardware", ""),
                shape=adopted.get("shape", ""),
                variant=adopted.get("variant", ""),
            )
            managed_note = " (已存在本地记录)" if adopted.get("already_managed") else ""
            self._log(
                job,
                f"[workbench] 已成功接管网页端实例 {adopted['endpoint']} -> 会话 '{adopted_name}' "
                f"({adopted.get('hardware', 'GPU')}){managed_note}。",
            )
            self._set_step(job, "adopt", "done", f"已接管为 {adopted_name}")
            return adopted_name

        try:
            # Step 0 (optional): Adopt orphan web Colab runtime when adopt_endpoint is provided
            adopted_web = False
            if req.mode == "existing" and adopt_endpoint:
                session_name = await _adopt_web_runtime(adopt_endpoint, session_name or None)
                adopted_web = True

            # Step 1: Provision or verify existing session
            current_step = "provision"
            self._set_step(job, "provision", "running")
            if req.mode == "provision_and_deploy":
                prov_req = ProvisionRequest(
                    session_name=session_name,
                    accelerator_type=req.accelerator_type,
                    accelerator=req.accelerator,
                    high_mem=req.high_mem,
                    confirm_billing=True,
                    acquire_policy=req.acquire_policy or AcquirePolicy(),
                )

                def _on_prov_snapshot(psnap: ProvisionJobSnapshot) -> None:
                    job.snapshot.provision_status = {
                        "job_id": psnap.job_id,
                        "status": psnap.status,
                        "phase": psnap.phase,
                        "round_num": psnap.round_num,
                        "attempt_count": psnap.attempt_count,
                        "current_candidate": psnap.current_candidate,
                        "elapsed_seconds": psnap.elapsed_seconds,
                        "next_retry_in_seconds": psnap.next_retry_in_seconds,
                        "last_error": psnap.last_error,
                        "acquired_hardware": psnap.acquired_hardware,
                        "acquired_source": psnap.acquired_source,
                        "fell_back": psnap.fell_back,
                    }
                    if psnap.status == "running":
                        if psnap.phase == "waiting_backoff" and psnap.next_retry_in_seconds is not None:
                            detail = f"第 {psnap.round_num} 轮繁忙 · {psnap.next_retry_in_seconds:.0f}s 后重试"
                        elif psnap.current_candidate:
                            detail = f"第 {psnap.round_num} 轮 · 尝试 {psnap.current_candidate}"
                        else:
                            detail = "正在智能获取算力..."
                        self._set_step(job, "provision", "running", detail)

                prov_snap = await self.provisioner.start_job(
                    prov_req,
                    on_log=on_line,
                    on_snapshot=_on_prov_snapshot,
                    notify_on_failure=False,
                )
                job.provision_job_id = prov_snap.job_id
                job.snapshot.provision_job_id = prov_snap.job_id
                self._emit(job, "snapshot", job.snapshot.model_dump())

                final_prov = await self.provisioner.wait_for_job(prov_snap.job_id)
                job.provision_job_id = None
                if final_prov.status == "cancelled":
                    raise asyncio.CancelledError()
                if final_prov.status != "succeeded":
                    raise RuntimeError(final_prov.last_error or "Colab 运行时获取失败。")

                session_name = final_prov.acquired_session_name or session_name
                job.snapshot.session_name = session_name
                actual_gpu = (final_prov.acquired_hardware or req.accelerator or "CPU").strip().upper()
                job.snapshot.actual_gpu = actual_gpu
                requested_gpu = requested_gpu or (req.accelerator or "CPU").strip().upper()
                job.snapshot.requested_gpu = requested_gpu

                source_tag_map = {
                    "created": "新建",
                    "adopted_timeout": "超时接管",
                    "reused_idle": "复用空闲",
                    "reused_orphan": "复用网页端",
                }
                src_tag = source_tag_map.get(final_prov.acquired_source or "created", "已就绪")
                fb_tag = " · 智能降级" if final_prov.fell_back else ""
                self._log(
                    job,
                    f"[workbench] 运行时就绪: 会话 '{session_name}' | 目标显卡: {requested_gpu} -> 实际获取: {actual_gpu} ({src_tag}{fb_tag})",
                )
                _maybe_adapt_for_t4(actual_gpu)
                self._set_step(
                    job,
                    "provision",
                    "done",
                    f"{actual_gpu} ({src_tag}{fb_tag}) · {session_name}",
                )
            else:
                self._log(job, f"[workbench] Verifying existing session '{session_name}'...")
                sessions = await self.colab.list_sessions()
                if not any(s.name == session_name and not s.is_orphan for s in sessions):
                    # Also allow selecting an orphan endpoint directly via session_name
                    orphan_match = next(
                        (s for s in sessions if s.is_orphan and s.endpoint == session_name),
                        None,
                    )
                    if orphan_match is not None and not adopted_web:
                        session_name = await _adopt_web_runtime(orphan_match.endpoint, None)
                        adopted_web = True
                        current_step = "provision"
                        self._set_step(job, "provision", "running")
                        sessions = await self.colab.list_sessions()

                matched_sess = next((s for s in sessions if s.name == session_name and not s.is_orphan), None)
                if matched_sess is None:
                    raise RuntimeError(
                        f"Session '{session_name}' is not active on Colab server. Refresh sessions or use 'Provision + Deploy'."
                    )
                actual_gpu = (matched_sess.hardware or "CPU").strip().upper()
                job.snapshot.actual_gpu = actual_gpu
                detail_msg = f"复用已接管网页端会话 {session_name}" if adopted_web else f"复用已有会话 {session_name}"
                self._set_step(job, "provision", "done", detail_msg)

            # Best-effort fetch Colab Web URL
            colab_url: Optional[str] = None
            try:
                colab_url = await self.colab.get_url(session_name)
            except Exception:
                pass

            # Step 2: Inspect GPU
            current_step = "inspect_gpu"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "inspect_gpu", "running")
            await self.colab.run_remote_bash(
                session_name,
                generate_gpu_inspect_script(),
                force=force_ssh,
                identity=identity,
                timeout=60.0,
                on_line=on_line,
            )
            gpu_info = await self.colab.inspect_gpu(session_name, force=False, identity=identity)
            gpu_summary = (
                f"{gpu_info.devices[0].name} ({gpu_info.devices[0].memory_total_mb} MB)"
                if gpu_info.devices
                else "CPU / No GPU"
            )
            preset_vram_gb = _find_preset_vram_gb(effective_config.model_id)
            actual_usable_vram_gb: Optional[float] = None
            if gpu_info.devices:
                device_names = [d.name for d in gpu_info.devices]
                _maybe_adapt_for_t4(actual_gpu, device_names)
                dev0 = gpu_info.devices[0]
                actual_total_gb = dev0.memory_total_mb / 1024.0
                actual_free_gb = dev0.memory_free_mb / 1024.0 if dev0.memory_free_mb > 0 else actual_total_gb * 0.94
                actual_usable_vram_gb = min(actual_free_gb, actual_total_gb)
                if preset_vram_gb and actual_usable_vram_gb > 0 and preset_vram_gb > actual_usable_vram_gb * 0.95:
                    if effective_config.engine == "ollama":
                        self._log(
                            job,
                            f"[workbench] ⚠️ 显存提示：模型预估需要 ~{preset_vram_gb:g} GB 显存，当前 {dev0.name} "
                            f"可用显存仅约 {actual_usable_vram_gb:.1f} GB；Ollama 极可能将部分权重静默卸载到慢速 CPU（导致连接成功但响应卡顿数分钟），建议改用更小模型或升级 L4/A100。",
                        )
                    else:
                        self._log(
                            job,
                            f"[workbench] ⚠️ 显存提示：模型预估需要 ~{preset_vram_gb:g} GB 显存，当前 {dev0.name} "
                            f"可用显存约 {actual_usable_vram_gb:.1f} GB（物理 {actual_total_gb:.1f} GB）；极可能出现 CUDA OOM，建议改用 Ollama 4-bit GGUF、AWQ 量化或换用 L4/A100。",
                        )
            elif actual_gpu and actual_gpu in _GPU_VRAM_ESTIMATE_GB:
                actual_usable_vram_gb = _GPU_VRAM_ESTIMATE_GB[actual_gpu]
                if preset_vram_gb and preset_vram_gb > actual_usable_vram_gb:
                    self._log(
                        job,
                        f"[workbench] ⚠️ 显存提示：模型预估需要 ~{preset_vram_gb:g} GB，实际获取显卡 {actual_gpu} 可用显存约 {actual_usable_vram_gb:g} GB，可能显存不足或触发 CPU 卸载。",
                    )
            self._set_step(job, "inspect_gpu", "done", gpu_summary)

            # Step 3: Install Engine
            current_step = "install_engine"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "install_engine", "running", f"安装 {req.config.engine}")
            install_script = (
                generate_vllm_install_script()
                if req.config.engine == "vllm"
                else generate_ollama_install_script()
            )
            await self.colab.run_remote_bash(
                session_name,
                install_script,
                force=False,
                identity=identity,
                timeout=900.0,
                on_line=on_line,
            )
            self._set_step(job, "install_engine", "done", f"{req.config.engine} 已就绪")

            # Step 4: Configure safe env secrets + Launch server
            current_step = "start_server"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "start_server", "running", req.config.model_id)
            hf_token = self.secrets.get_hf_token()
            hf_endpoint = self.secrets.get_hf_endpoint()
            if hf_token or hf_endpoint:
                self._log(job, "[workbench] Syncing local HF environment safely (chmod 600, masked)...")
                await self.colab.run_remote_bash(
                    session_name,
                    generate_secret_env_script(hf_token=hf_token, hf_endpoint=hf_endpoint),
                    force=False,
                    identity=identity,
                    timeout=60.0,
                    on_line=on_line,
                )

            launch_script = (
                generate_vllm_launch_script(effective_config)
                if effective_config.engine == "vllm"
                else generate_ollama_launch_script(
                    effective_config,
                    gpu_vram_gb=actual_usable_vram_gb,
                    model_vram_gb=preset_vram_gb,
                )
            )
            log_offset_before_launch = len(job.snapshot.logs)
            await self.colab.run_remote_bash(
                session_name,
                launch_script,
                force=False,
                identity=identity,
                timeout=1800.0,  # Ollama pull + warmup can take several minutes
                on_line=on_line,
            )
            launch_logs = job.snapshot.logs[log_offset_before_launch:]
            cpu_offloaded = any("offloaded model layers to CPU" in ln for ln in launch_logs)
            start_detail = (
                f"⚠️ 已启动 (远端 :{remote_port} · 检测到 CPU 卸载，响应将极慢)"
                if cpu_offloaded
                else f"服务已启动 (远端 :{remote_port})"
            )
            self._set_step(job, "start_server", "done", start_detail)

            # Step 5: Wait for remote /v1/models
            current_step = "wait_remote_ready"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "wait_remote_ready", "running", f"等待 127.0.0.1:{remote_port}/v1/models 就绪")
            await self.colab.run_remote_bash(
                session_name,
                generate_remote_ready_script(remote_port, timeout_seconds=900),
                force=False,
                identity=identity,
                timeout=960.0,
                on_line=on_line,
            )
            self._set_step(job, "wait_remote_ready", "done", f"远端 127.0.0.1:{remote_port}/v1/models 正常")

            # Step 6: Open local SSH tunnel
            current_step = "open_tunnel"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "open_tunnel", "running", f"127.0.0.1:{local_port} -> :{remote_port}")
            tunnel_info = await self.tunnels.start_tunnel(
                session_name=session_name,
                local_port=local_port,
                remote_port=remote_port,
                force=force_ssh,
                identity=identity,
            )
            if tunnel_info.status != "connected":
                raise RuntimeError(tunnel_info.last_error or "Failed to establish local SSH tunnel.")
            self._log(job, f"[workbench] SSH tunnel connected: http://127.0.0.1:{local_port}/v1")
            self._set_step(job, "open_tunnel", "done", f"本地端口 :{local_port} 已连通")

            # Step 7: Verify local API health
            current_step = "verify_local"
            step_log_offset = len(job.snapshot.logs)
            self._set_step(job, "verify_local", "running")
            verified_models = await self._verify_local_models(local_port)
            self._log(job, f"[workbench] Local API verified! Models: {verified_models}")

            record = DeploymentRecord(
                session_name=session_name,
                engine=effective_config.engine,
                model_id=effective_config.model_id,
                served_model_name=effective_config.served_model_name,
                remote_port=remote_port,
                local_port=local_port,
                config=effective_config.model_dump(),
                colab_url=colab_url,
                gpu_info=gpu_info,
                requested_gpu=requested_gpu,
                actual_gpu=actual_gpu,
                last_verified_models=verified_models,
            )
            self.state.upsert_deployment(record)
            if req.config.set_as_active or not self.state.get_active_session():
                self.state.set_active_session(session_name)
                self._log(job, f"[workbench] Set '{session_name}' as Active Unified API Gateway Target.")

            self._set_step(job, "verify_local", "done", f"已就绪 ({', '.join(verified_models[:2]) or req.config.model_id})")
            job.snapshot.status = "succeeded"
            job.snapshot.finished_at = utc_now_iso()
            self._emit(job, "done", job.snapshot.model_dump())

            gpu_notify_label = (
                f"{gpu_info.devices[0].name} ({gpu_info.devices[0].memory_total_mb} MB)"
                if gpu_info and gpu_info.devices
                else (actual_gpu or requested_gpu or "CPU")
            )
            await self._safe_notify_deploy(
                succeeded=True,
                session_name=session_name,
                model_id=effective_config.model_id,
                engine=effective_config.engine,
                gpu_label=gpu_notify_label,
                served_model_name=effective_config.served_model_name,
                verified_models=verified_models,
            )

        except asyncio.CancelledError:
            self._set_step(job, current_step, "failed", "已取消")
            job.snapshot.status = "cancelled"
            job.snapshot.finished_at = utc_now_iso()
            self._emit(job, "done", job.snapshot.model_dump())
            raise
        except (ColabCLIError, Exception) as exc:
            extra_tail = ""
            if current_step in ("start_server", "wait_remote_ready") and session_name:
                exc_stderr = exc.stderr if isinstance(exc, ColabCLIError) else ""
                has_diag = (
                    "=== Last " in exc_stderr
                    or "=== Key Error Lines" in exc_stderr
                    or bool(_OOM_PATTERNS.search(exc_stderr))
                )
                if not has_diag:
                    try:
                        tail_res = await self.colab.run_remote_bash(
                            session_name,
                            generate_tail_server_log_script(lines=80),
                            force=False,
                            identity=identity,
                            timeout=15.0,
                        )
                        extra_tail = tail_res.combined_output.strip()
                        if extra_tail:
                            self._log(job, "[workbench] === Remote Server Log Tail (auto-collected on failure) ===")
                            for line in extra_tail.splitlines()[-80:]:
                                self._log(job, line)
                    except Exception:
                        pass

            step_logs = job.snapshot.logs[step_log_offset:]
            step_detail, concise_error = summarize_deploy_error(
                exc,
                current_step,
                logs=step_logs or job.snapshot.logs,
                extra_tail=extra_tail,
                model_id=effective_config.model_id,
                gpu_label=actual_gpu or requested_gpu,
                engine=effective_config.engine,
            )
            secret_vals = self.secrets.active_secret_values()
            safe_detail = redact_secrets(step_detail, secret_vals)
            safe_error = redact_secrets(concise_error, secret_vals)
            self._set_step(job, current_step, "failed", safe_detail[:220])
            self._log(job, f"[workbench] FAILED at step '{current_step}': {safe_error}")
            job.snapshot.status = "failed"
            job.snapshot.error = safe_error
            job.snapshot.finished_at = utc_now_iso()
            self._emit(job, "done", job.snapshot.model_dump())

            await self._safe_notify_deploy(
                succeeded=False,
                session_name=session_name or job.snapshot.session_name,
                model_id=effective_config.model_id,
                engine=effective_config.engine,
                gpu_label=actual_gpu or requested_gpu,
                served_model_name=effective_config.served_model_name,
                error_summary=safe_error,
                failed_step=current_step,
            )

    async def _safe_notify_deploy(
        self,
        *,
        succeeded: bool,
        session_name: str,
        model_id: str,
        engine: str,
        gpu_label: Optional[str] = None,
        served_model_name: Optional[str] = None,
        verified_models: Optional[List[str]] = None,
        error_summary: Optional[str] = None,
        failed_step: Optional[str] = None,
    ) -> None:
        if self.notifier is None:
            return
        try:
            await self.notifier.notify_deploy_result(
                succeeded=succeeded,
                session_name=session_name,
                model_id=model_id,
                engine=engine,
                gpu_label=gpu_label,
                served_model_name=served_model_name,
                verified_models=verified_models,
                error_summary=error_summary,
                failed_step=failed_step,
            )
        except Exception:
            # Notifications are strictly best-effort and must never break deployments
            pass

    async def _verify_local_models(self, local_port: int, retries: int = 10) -> List[str]:
        url = f"http://127.0.0.1:{local_port}/v1/models"
        last_err: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
            for _ in range(retries):
                try:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        items = data.get("data", []) if isinstance(data, dict) else []
                        return [str(m.get("id")) for m in items if isinstance(m, dict) and m.get("id")]
                except Exception as exc:
                    last_err = exc
                await asyncio.sleep(1.0)
        raise RuntimeError(f"Local tunnel health check failed at {url}: {last_err}")
