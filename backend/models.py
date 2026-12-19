"""Pydantic models for Colab LLM Workbench."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


AcceleratorKind = Literal["cpu", "gpu", "tpu"]
ServingEngine = Literal["vllm", "ollama"]
TunnelState = Literal["stopped", "starting", "connected", "error"]
StepState = Literal["pending", "running", "done", "failed", "skipped"]
ProvisionJobStatus = Literal["running", "succeeded", "failed", "cancelled"]
ProvisionErrorKind = Literal[
    "capacity_transient",
    "timeout_ambiguous",
    "entitlement_rejected",
    "auth_or_fatal",
]
AcquireSource = Literal["created", "adopted_timeout", "reused_idle", "reused_orphan"]


class UsageInfo(BaseModel):
    balance: Optional[float] = None
    usage_rate_hourly: Optional[float] = None
    active_assignments: int = 0
    raw_output: str = ""
    fetched_at: str = Field(default_factory=utc_now_iso)


class ColabSession(BaseModel):
    name: str
    endpoint: str
    hardware: str
    shape: str = "STANDARD"
    variant: str = "DEFAULT"
    status: Optional[str] = None
    last_execution: Optional[str] = None
    is_orphan: bool = False
    source: Optional[str] = None

    @property
    def target_id(self) -> str:
        """Identifier accepted by `colab stop -s` (endpoint if orphaned)."""
        return self.endpoint if self.is_orphan else self.name


class AdoptSessionRequest(BaseModel):
    endpoint: str
    name: Optional[str] = None

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("endpoint cannot be empty")
        return cleaned

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if cleaned == "?":
            raise ValueError("Session name cannot be '?'")
        for ch in cleaned:
            if not (ch.isalnum() or ch in ("-", "_")):
                raise ValueError("Session name may only contain letters, digits, '-' and '_'")
        return cleaned


class GpuDeviceInfo(BaseModel):
    name: str
    memory_total_mb: int
    memory_used_mb: int
    memory_free_mb: int
    utilization_gpu_pct: Optional[int] = None
    temperature_c: Optional[int] = None
    driver_version: Optional[str] = None


class GpuInspectResult(BaseModel):
    session: str
    has_gpu: bool = False
    devices: List[GpuDeviceInfo] = Field(default_factory=list)
    raw_output: str = ""
    checked_at: str = Field(default_factory=utc_now_iso)


class AcquirePolicy(BaseModel):
    """Resilient GPU hunting, backoff, high-mem drop, fallback, and reuse policy."""

    auto_retry: bool = True
    max_wait_minutes: int = Field(default=15, ge=0, le=1440)
    initial_backoff_sec: float = Field(default=8.0, ge=0.0, le=600.0)
    max_backoff_sec: float = Field(default=35.0, ge=0.0, le=1800.0)
    drop_high_mem_fallback: bool = True
    fallback_accelerators: Optional[List[str]] = None
    reuse_existing_idle: bool = False

    @field_validator("fallback_accelerators")
    @classmethod
    def validate_fallback_accelerators(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        cleaned: List[str] = []
        seen: set[str] = set()
        tpu_canon = {"V5E1": "v5e1", "V6E1": "v6e1"}
        for item in v:
            raw = str(item or "").strip()
            if not raw:
                continue
            upper = raw.upper()
            norm = tpu_canon.get(upper, upper)
            if norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return cleaned

    def model_post_init(self, __context: Any) -> None:
        if self.max_backoff_sec < self.initial_backoff_sec:
            self.max_backoff_sec = self.initial_backoff_sec


class ProvisionRequest(BaseModel):
    session_name: Optional[str] = None
    accelerator_type: AcceleratorKind = "gpu"
    accelerator: Optional[str] = "T4"
    high_mem: bool = False
    confirm_billing: bool = False
    acquire_policy: Optional[AcquirePolicy] = None

    @field_validator("session_name")
    @classmethod
    def validate_session_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        for ch in cleaned:
            if not (ch.isalnum() or ch in ("-", "_")):
                raise ValueError("Session name may only contain letters, digits, '-' and '_'")
        return cleaned


class ProvisionJobSnapshot(BaseModel):
    job_id: str
    session_name: str
    requested_accelerator_type: AcceleratorKind = "gpu"
    requested_accelerator: Optional[str] = None
    requested_high_mem: bool = False
    status: ProvisionJobStatus = "running"
    phase: str = "initializing"
    round_num: int = 0
    attempt_count: int = 0
    current_candidate: Optional[str] = None
    current_accelerator: Optional[str] = None
    current_high_mem: bool = False
    ineligible_accelerators: List[str] = Field(default_factory=list)
    candidate_plan: List[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    next_retry_in_seconds: Optional[float] = None
    last_error: Optional[str] = None
    last_error_kind: Optional[ProvisionErrorKind] = None
    acquired_session_name: Optional[str] = None
    acquired_endpoint: Optional[str] = None
    acquired_hardware: Optional[str] = None
    acquired_shape: Optional[str] = None
    acquired_high_mem: Optional[bool] = None
    acquired_source: Optional[AcquireSource] = None
    fell_back: bool = False
    colab_url: Optional[str] = None
    policy: AcquirePolicy = Field(default_factory=AcquirePolicy)
    logs: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    finished_at: Optional[str] = None


class DeployConfig(BaseModel):
    engine: ServingEngine = "vllm"
    model_id: str
    served_model_name: Optional[str] = None
    remote_port: Optional[int] = None
    local_port: Optional[int] = None
    # vLLM specific
    enable_auto_tool_choice: bool = True
    tool_call_parser: Optional[str] = "hermes"
    max_model_len: Optional[int] = None
    gpu_memory_utilization: float = 0.90
    quantization: Optional[str] = None
    dtype: Optional[str] = None
    extra_args: str = ""
    # Tunnel / Gateway options
    force_ssh: bool = False
    set_as_active: bool = True

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("model_id cannot be empty")
        return cleaned

    def effective_remote_port(self) -> int:
        if self.remote_port:
            return self.remote_port
        return 11434 if self.engine == "ollama" else 8000


class DeployRequest(BaseModel):
    mode: Literal["existing", "provision_and_deploy"] = "existing"
    session_name: Optional[str] = None
    adopt_endpoint: Optional[str] = None
    # Provisioning fields used when mode == "provision_and_deploy"
    accelerator_type: AcceleratorKind = "gpu"
    accelerator: Optional[str] = "T4"
    high_mem: bool = False
    confirm_billing: bool = False
    acquire_policy: Optional[AcquirePolicy] = None
    # Serving config
    config: DeployConfig

    @field_validator("adopt_endpoint")
    @classmethod
    def validate_adopt_endpoint(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class DeploymentRecord(BaseModel):
    session_name: str
    engine: ServingEngine
    model_id: str
    served_model_name: Optional[str] = None
    remote_port: int
    local_port: int
    config: Dict[str, Any] = Field(default_factory=dict)
    colab_url: Optional[str] = None
    gpu_info: Optional[GpuInspectResult] = None
    requested_gpu: Optional[str] = None
    actual_gpu: Optional[str] = None
    deployed_at: str = Field(default_factory=utc_now_iso)
    last_verified_models: List[str] = Field(default_factory=list)


class TunnelInfo(BaseModel):
    session_name: str
    local_port: int
    remote_port: int
    status: TunnelState = "stopped"
    pid: Optional[int] = None
    force: bool = False
    started_at: Optional[str] = None
    last_error: Optional[str] = None
    logs: List[str] = Field(default_factory=list)


class TunnelStartRequest(BaseModel):
    session_name: str
    local_port: Optional[int] = None
    remote_port: Optional[int] = None
    force: bool = False


class PipelineStepStatus(BaseModel):
    key: str
    label: str
    status: StepState = "pending"
    detail: str = ""


class DeployJobSnapshot(BaseModel):
    job_id: str
    session_name: str
    mode: str
    engine: ServingEngine
    model_id: str
    status: Literal["running", "succeeded", "failed", "cancelled"] = "running"
    steps: List[PipelineStepStatus] = Field(default_factory=list)
    logs: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    local_port: Optional[int] = None
    remote_port: Optional[int] = None
    requested_gpu: Optional[str] = None
    actual_gpu: Optional[str] = None
    provision_job_id: Optional[str] = None
    provision_status: Optional[Dict[str, Any]] = None
    created_at: str = Field(default_factory=utc_now_iso)
    finished_at: Optional[str] = None


class NotificationSettings(BaseModel):
    notify_on_provision_success: bool = True
    notify_on_deploy_complete: bool = True
    notify_on_provision_failed: bool = True


class SettingsUpdateRequest(BaseModel):
    hf_token: Optional[str] = None
    clear_hf_token: bool = False
    hf_endpoint: Optional[str] = None
    workbench_api_key: Optional[str] = None
    clear_workbench_api_key: bool = False
    ssh_identity: Optional[str] = None
    wecom_webhook_url: Optional[str] = None
    clear_wecom_webhook_url: bool = False
    notify_on_provision_success: Optional[bool] = None
    notify_on_deploy_complete: Optional[bool] = None
    notify_on_provision_failed: Optional[bool] = None

    @field_validator("wecom_webhook_url")
    @classmethod
    def validate_wecom_webhook_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if not cleaned.startswith(("https://", "http://")):
            raise ValueError("WECOM_WEBHOOK_URL 必须以 https:// 或 http:// 开头")
        return cleaned


class FavoriteToggleRequest(BaseModel):
    preset_id: str

    @field_validator("preset_id")
    @classmethod
    def validate_preset_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("preset_id cannot be empty")
        return cleaned


class WorkbenchState(BaseModel):
    active_session: Optional[str] = None
    deployments: Dict[str, DeploymentRecord] = Field(default_factory=dict)
    adopted_sessions: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    favorite_presets: List[str] = Field(default_factory=list)
    notifications: NotificationSettings = Field(default_factory=NotificationSettings)
    next_local_port: int = 18000
    updated_at: str = Field(default_factory=utc_now_iso)
