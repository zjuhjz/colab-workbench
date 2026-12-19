"""Wrapper and output parsers for official Google Colab CLI (`colab` v0.8.1)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend.config import resolve_colab_bin
from backend.models import (
    AcceleratorKind,
    ColabSession,
    GpuDeviceInfo,
    GpuInspectResult,
    ProvisionErrorKind,
    UsageInfo,
)

VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
VALID_TPUS = ("v5e1", "v6e1")
SINGLE_SHAPE_ACCELERATORS = {"L4", "V5E1", "V6E1"}

DEFAULT_FALLBACK_CHAINS: Dict[str, List[str]] = {
    "H100": ["A100", "L4", "T4"],
    "A100": ["L4", "T4"],
    "G4": ["L4", "T4"],
    "L4": ["T4"],
    "T4": [],
    "v6e1": ["v5e1"],
    "v5e1": [],
    "CPU": [],
}

_USAGE_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_USAGE_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_USAGE_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)

# Format from colab_cli/commands/session.py:
# [name] endpoint | Hardware: X | Shape: Y | Variant: Z[ | Status: W]
_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]+?)"
    r"(?:\s*\|\s*Shape:\s*(?P<shape>[^|]+?))?"
    r"(?:\s*\|\s*Variant:\s*(?P<variant>[^|]+?))?"
    r"(?:\s*\|\s*Status:\s*(?P<status>.+?))?$"
)
_LAST_EXEC_RE = re.compile(r"^\s+Last Execution:\s*(.+)$")
_URL_RE = re.compile(r"https?://\S+")
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

_ADOPT_SESSION_SCRIPT = r"""
import json
import re
import sys

_real_stdout = sys.stdout
sys.stdout = sys.stderr

def _emit(obj):
    _real_stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _real_stdout.flush()

def _hw_label(acc_val):
    return "CPU" if (not acc_val or acc_val == "NONE") else str(acc_val)

try:
    from colab_cli.common import state
    from colab_cli.state import SessionState

    payload = json.loads(sys.stdin.read() or "{}")
    endpoint = str(payload.get("endpoint") or "").strip()
    raw_name = payload.get("name")
    requested_name = str(raw_name).strip() if raw_name is not None else None
    if requested_name == "":
        requested_name = None

    if not endpoint:
        _emit({"ok": False, "error_code": "invalid_name", "error": "endpoint is required."})
        sys.exit(0)

    assignments = state.client.list_assignments()
    target = next((a for a in assignments if a.endpoint == endpoint), None)
    if target is None:
        _emit({
            "ok": False,
            "error_code": "not_found",
            "error": f"Endpoint '{endpoint}' is no longer active on Colab server. Please refresh sessions.",
        })
        sys.exit(0)

    hardware = _hw_label(target.accelerator.value)
    shape = target.machine_shape.name
    variant = target.variant.name

    existing = state.store.list()
    for existing_name, existing_sess in existing.items():
        if existing_sess.endpoint == endpoint:
            _emit({
                "ok": True,
                "name": existing_name,
                "endpoint": target.endpoint,
                "hardware": hardware,
                "shape": shape,
                "variant": variant,
                "already_managed": True,
            })
            sys.exit(0)

    if requested_name is not None:
        if requested_name == "?" or not re.fullmatch(r"[A-Za-z0-9_-]+", requested_name):
            _emit({
                "ok": False,
                "error_code": "invalid_name",
                "error": "Session name may only contain letters, digits, '-' and '_', and cannot be '?'.",
            })
            sys.exit(0)
        if requested_name in existing:
            _emit({
                "ok": False,
                "error_code": "name_conflict",
                "error": f"Session name '{requested_name}' is already taken by endpoint '{existing[requested_name].endpoint}'. Choose a different name.",
            })
            sys.exit(0)
        chosen_name = requested_name
    else:
        hw_slug = re.sub(r"[^a-z0-9]+", "", hardware.lower()) or "vm"
        ep_alnum = re.sub(r"[^a-z0-9]+", "", target.endpoint.lower())
        ep_suffix = ep_alnum[-4:] if len(ep_alnum) >= 4 else (ep_alnum or "0000")
        base_name = f"web-{hw_slug}-{ep_suffix}"
        chosen_name = base_name
        idx = 2
        while chosen_name in existing:
            chosen_name = f"{base_name}-{idx}"
            idx += 1

    rpi = target.runtime_proxy_info
    session_state = SessionState(
        name=chosen_name,
        token=rpi.token,
        url=rpi.url,
        endpoint=target.endpoint,
        token_expires_at=rpi.expires_at(),
        variant=variant,
        accelerator=target.accelerator.value,
        machine_shape=shape,
    )
    state.store.add(session_state)

    try:
        if hasattr(state, "history") and hasattr(state.history, "log_event"):
            state.history.log_event(
                chosen_name,
                "session_adopted",
                {
                    "endpoint": target.endpoint,
                    "variant": variant,
                    "accelerator": target.accelerator.value,
                    "machine_shape": shape,
                    "source": "web_adopted",
                },
            )
    except Exception:
        pass

    _emit({
        "ok": True,
        "name": chosen_name,
        "endpoint": target.endpoint,
        "hardware": hardware,
        "shape": shape,
        "variant": variant,
        "already_managed": False,
    })
except Exception as exc:
    _emit({
        "ok": False,
        "error_code": "adopt_failed",
        "error": f"{type(exc).__name__}: {exc}",
    })
"""


class ColabCLIError(RuntimeError):
    """Raised when a `colab` CLI command exits non-zero or times out."""

    def __init__(
        self,
        message: str,
        returncode: int = 1,
        stdout: str = "",
        stderr: str = "",
        error_code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.error_code = error_code


@dataclass
class CommandResult:
    argv: List[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def combined_output(self) -> str:
        parts = [p for p in (self.stdout.strip(), self.stderr.strip()) if p]
        return "\n".join(parts)


@dataclass(frozen=True)
class ClassifiedProvisionError:
    """Structured classification for a `colab new` allocation failure."""

    kind: ProvisionErrorKind
    summary_zh: str
    raw_message: str
    http_status: Optional[int] = None
    retryable: bool = False
    ineligible_accelerator: bool = False


_HTTP_TRANSIENT_RE = re.compile(
    r"(?:http\s*(502|503|504)\b|\b(502|503|504)\s+(?:bad gateway|service unavailable|gateway timeout)|status[=:\s]+(502|503|504)\b)",
    re.IGNORECASE,
)
_TIMEOUT_RE = re.compile(
    r"(?:readtimeout|read timed out|allocation request.*timed out|command timed out|connecttimeout|timed out)",
    re.IGNORECASE,
)
_ENTITLEMENT_RE = re.compile(
    r"(?:backend rejected accelerator|http\s*400.*rejected|not have quota or entitlement for this accelerator|unsupported accelerator)",
    re.IGNORECASE,
)
_CAPACITY_RE = re.compile(
    r"(?:toomanyassignmentserror|precondition failed|allocation refused|capacity.*unavailable|temporarily unavailable|resource exhausted|no gpu available|http\s*429|too many requests|connectionerror|connection reset|remotedisconnected|temporary failure in name resolution|http\s*500\b|500 internal server error)",
    re.IGNORECASE,
)
_CLI_MISSING_RE = re.compile(
    r"(?:command not found|no such file or directory|filenotfounderror|unable to locate python interpreter)",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(
    r"(?:http\s*(?:401|403)\b|\b(?:401|403)\s+(?:unauthorized|forbidden)|oauth|unauthenticated|unauthorized|invalid_grant|token.*expired|refresh.*token|colab login|not logged in|credentials|access denied)",
    re.IGNORECASE,
)
_TOS_RE = re.compile(
    r"(?:terms of service|tos not accepted|accept.*tos)",
    re.IGNORECASE,
)


def default_fallback_chain(
    accelerator: Optional[str],
    accelerator_type: AcceleratorKind = "gpu",
) -> List[str]:
    """Return the smart ordered fallback accelerator list for a primary target."""
    if accelerator_type == "cpu" or not accelerator:
        return []
    raw = accelerator.strip()
    if accelerator_type == "tpu":
        tpu_map = {t.upper(): t for t in VALID_TPUS}
        norm = tpu_map.get(raw.upper(), raw)
        return list(DEFAULT_FALLBACK_CHAINS.get(norm, []))
    return list(DEFAULT_FALLBACK_CHAINS.get(raw.upper(), []))


def classify_provision_error(
    message: str,
    *,
    returncode: Optional[int] = None,
    error_code: Optional[str] = None,
) -> ClassifiedProvisionError:
    """Classify real `google-colab-cli` v0.8.1 allocation errors into actionable categories.

    Order is deliberate:
    1. Timeout (ambiguous server state -> must check `colab sessions` before retrying!)
    2. HTTP 400 entitlement rejection (skip this accelerator for the remainder of the hunt)
    3. HTTP 502/503/504 & capacity/precondition transient errors (NOTE: colab-cli's 502/503/504
       message mentions TOS as a general hint, so transient HTTP status MUST be matched before TOS!)
    4. Auth / CLI missing / TOS / fatal parameter errors
    """
    raw = (message or "").strip()
    short_raw = raw.splitlines()[-1][:220] if raw else "未知错误"

    # 1. Ambiguous timeouts (server may have allocated the VM!)
    if returncode == -1 or error_code == "timeout" or _TIMEOUT_RE.search(raw):
        return ClassifiedProvisionError(
            kind="timeout_ambiguous",
            summary_zh="分配请求超时（云端可能已成功创建实例，正在核查 colab sessions 防止重复计费）",
            raw_message=raw,
            retryable=True,
        )

    # 2. HTTP 400 accelerator entitlement / quota rejection
    if _ENTITLEMENT_RE.search(raw):
        return ClassifiedProvisionError(
            kind="entitlement_rejected",
            summary_zh="后端拒绝该加速器规格 (HTTP 400，账号可能无配额或订阅权限)，将跳过此规格并尝试降级候选",
            raw_message=raw,
            http_status=400,
            retryable=False,
            ineligible_accelerator=True,
        )

    # 3. Transient capacity errors (HTTP 502/503/504 checked BEFORE TOS hint text!)
    m_http = _HTTP_TRANSIENT_RE.search(raw)
    if m_http:
        code_str = next((g for g in m_http.groups() if g), "503")
        code = int(code_str)
        return ClassifiedProvisionError(
            kind="capacity_transient",
            summary_zh=f"Colab 后端返回 HTTP {code}（当前规格算力暂时紧张或机形不可用），将自动重试或降级",
            raw_message=raw,
            http_status=code,
            retryable=True,
        )

    if _CAPACITY_RE.search(raw):
        return ClassifiedProvisionError(
            kind="capacity_transient",
            summary_zh="分配暂被拒绝（算力紧张 / precondition failed / 并发受限），将自动重试或降级",
            raw_message=raw,
            retryable=True,
        )

    # 4. Auth / CLI / TOS / Fatal errors
    if error_code == "python_not_found" or _CLI_MISSING_RE.search(raw):
        return ClassifiedProvisionError(
            kind="auth_or_fatal",
            summary_zh="未找到 google-colab-cli (`colab`) 可执行文件或运行环境，请检查安装与 COLAB_BIN 配置。",
            raw_message=raw,
            retryable=False,
        )

    if _AUTH_RE.search(raw):
        return ClassifiedProvisionError(
            kind="auth_or_fatal",
            summary_zh="Google Colab OAuth 认证失效或权限不足，请在终端执行 `colab login` 重新登录后再试。",
            raw_message=raw,
            retryable=False,
        )

    if _TOS_RE.search(raw):
        return ClassifiedProvisionError(
            kind="auth_or_fatal",
            summary_zh="账号尚未接受 Google Colab 服务条款，请先在浏览器打开 https://colab.research.google.com/ 接受条款后再试。",
            raw_message=raw,
            retryable=False,
        )

    return ClassifiedProvisionError(
        kind="auth_or_fatal",
        summary_zh=f"分配遇到不可自动重试的错误，已停止：{short_raw}",
        raw_message=raw,
        retryable=False,
    )


# ---------------------------------------------------------------------------
# Pure command builders (tested directly)
# ---------------------------------------------------------------------------

def generate_session_name(prefix: str = "llm") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


def validate_session_name(name: str) -> str:
    """Validate a local colab-cli session name."""
    cleaned = (name or "").strip()
    if not cleaned or cleaned == "?" or not _SESSION_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            "Session name must be non-empty, cannot be '?', and may only contain letters, digits, '-' and '_'."
        )
    return cleaned


def _is_executable_file(path: str) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def _resolve_colab_python(colab_bin: Optional[str] = None) -> str:
    """Resolve the Python interpreter that owns the installed `google-colab-cli` package.

    Inspects the `#!...` shebang line of the `colab` executable first, then checks
    sibling `python`/`python3` binaries next to the resolved executable.
    """
    explicit = colab_bin is not None
    raw_bin = colab_bin or resolve_colab_bin()

    bin_path: Optional[Path] = None
    if os.path.sep in raw_bin or (os.path.altsep and os.path.altsep in raw_bin):
        candidate = Path(os.path.expanduser(raw_bin))
        if candidate.is_file():
            bin_path = candidate
    else:
        found = shutil.which(raw_bin)
        if found:
            bin_path = Path(found)
        else:
            candidate = Path(os.path.expanduser(raw_bin))
            if candidate.is_file():
                bin_path = candidate

    if bin_path is not None:
        try:
            with bin_path.open("rb") as fh:
                first_line = fh.readline(512).decode("utf-8", errors="replace").strip()
            if first_line.startswith("#!"):
                shebang = first_line[2:].strip()
                if _is_executable_file(shebang):
                    return shebang
                tokens = shlex.split(shebang)
                if tokens:
                    interp = tokens[0]
                    if os.path.basename(interp) == "env":
                        target = None
                        for tok in tokens[1:]:
                            if tok.startswith("-") or "=" in tok:
                                continue
                            target = tok
                            break
                        if target:
                            resolved_env = target if _is_executable_file(target) else shutil.which(target)
                            if resolved_env and _is_executable_file(resolved_env):
                                return resolved_env
                    else:
                        if _is_executable_file(interp):
                            return interp
                        resolved_which = shutil.which(interp)
                        if resolved_which and _is_executable_file(resolved_which):
                            return resolved_which
        except OSError:
            pass

        # Fallback: sibling python interpreter next to resolved colab executable (e.g., symlinked venv)
        for parent in (bin_path.resolve().parent, bin_path.parent):
            for py_name in ("python", "python3"):
                sibling = parent / py_name
                if _is_executable_file(str(sibling)):
                    return str(sibling)

    # Final fallback only during automatic discovery (not explicit broken path overrides)
    if not explicit:
        uv_tool_py = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
        if _is_executable_file(str(uv_tool_py)):
            return str(uv_tool_py)

    raise ColabCLIError(
        f"Unable to locate Python interpreter for colab CLI ('{raw_bin}'). "
        "Ensure google-colab-cli is installed and executable.",
        returncode=1,
        error_code="python_not_found",
    )


def build_usage_cmd(colab_bin: Optional[str] = None) -> List[str]:
    return [colab_bin or resolve_colab_bin(), "usage"]


def build_sessions_cmd(colab_bin: Optional[str] = None) -> List[str]:
    return [colab_bin or resolve_colab_bin(), "sessions"]


def build_status_cmd(session: Optional[str] = None, colab_bin: Optional[str] = None) -> List[str]:
    cmd = [colab_bin or resolve_colab_bin(), "status"]
    if session:
        cmd.extend(["-s", session])
    return cmd


def build_new_cmd(
    session: str,
    accelerator_type: AcceleratorKind = "cpu",
    accelerator: Optional[str] = None,
    high_mem: bool = False,
    colab_bin: Optional[str] = None,
) -> List[str]:
    """Construct `colab new` command with strict accelerator validation."""
    if not session or not session.strip():
        raise ValueError("session name is required")

    cmd = [colab_bin or resolve_colab_bin(), "new", "-s", session.strip()]

    acc_upper = (accelerator or "").strip().upper()
    if accelerator_type == "gpu":
        if acc_upper not in VALID_GPUS:
            raise ValueError(f"Unsupported GPU accelerator '{accelerator}'. Supported: {', '.join(VALID_GPUS)}")
        cmd.extend(["--gpu", acc_upper])
    elif accelerator_type == "tpu":
        tpu_map = {t.upper(): t for t in VALID_TPUS}
        if acc_upper not in tpu_map:
            raise ValueError(f"Unsupported TPU accelerator '{accelerator}'. Supported: {', '.join(VALID_TPUS)}")
        cmd.extend(["--tpu", tpu_map[acc_upper]])
    elif accelerator_type == "cpu":
        pass
    else:
        raise ValueError(f"Unsupported accelerator_type: {accelerator_type}")

    if high_mem and acc_upper not in SINGLE_SHAPE_ACCELERATORS:
        cmd.append("--high-mem")

    return cmd


def build_stop_cmd(
    session: Optional[str] = None,
    *,
    all_sessions: bool = False,
    colab_bin: Optional[str] = None,
) -> List[str]:
    cmd = [colab_bin or resolve_colab_bin(), "stop"]
    if all_sessions:
        cmd.append("--all")
        return cmd
    if not session:
        raise ValueError("Either session or all_sessions=True must be provided")
    cmd.extend(["-s", session])
    return cmd


def build_url_cmd(session: str, colab_bin: Optional[str] = None) -> List[str]:
    if not session:
        raise ValueError("session is required")
    return [colab_bin or resolve_colab_bin(), "url", "-s", session]


def build_ssh_command_args(
    session: str,
    remote_cmd: Sequence[str],
    *,
    force: bool = False,
    identity: Optional[str] = None,
    colab_bin: Optional[str] = None,
) -> List[str]:
    """Build `colab ssh -s <session> [--force] [--identity ...] -- <cmd...>`."""
    cmd = [colab_bin or resolve_colab_bin(), "ssh", "-s", session]
    if force:
        cmd.append("--force")
    if identity:
        cmd.extend(["--identity", identity])
    cmd.append("--")
    cmd.extend(remote_cmd)
    return cmd


def build_exec_cmd(
    session: str,
    *,
    timeout: float = 30.0,
    colab_bin: Optional[str] = None,
) -> List[str]:
    return [colab_bin or resolve_colab_bin(), "exec", "-s", session, "--timeout", str(timeout)]


# ---------------------------------------------------------------------------
# Pure output parsers (tested directly)
# ---------------------------------------------------------------------------

def parse_usage_output(text: str) -> UsageInfo:
    """Parse stdout of `colab usage`."""
    balance_match = _USAGE_BALANCE_RE.search(text)
    rate_match = _USAGE_RATE_RE.search(text)
    active_match = _USAGE_ACTIVE_RE.search(text)

    return UsageInfo(
        balance=float(balance_match.group(1)) if balance_match else None,
        usage_rate_hourly=float(rate_match.group(1)) if rate_match else None,
        active_assignments=int(active_match.group(1)) if active_match else 0,
        raw_output=text.strip(),
    )


def parse_sessions_output(text: str) -> List[ColabSession]:
    """Parse stdout of `colab sessions` or `colab status`."""
    sessions: List[ColabSession] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("[colab]"):
            continue
        last_exec = _LAST_EXEC_RE.match(line)
        if last_exec and sessions:
            sessions[-1].last_execution = last_exec.group(1).strip()
            continue

        m = _SESSION_LINE_RE.match(line.strip())
        if not m:
            continue
        name = m.group("name").strip()
        endpoint = m.group("endpoint").strip()
        hardware = m.group("hardware").strip()
        shape = (m.group("shape") or "STANDARD").strip()
        variant = (m.group("variant") or "DEFAULT").strip()
        status = m.group("status").strip() if m.group("status") else None
        sessions.append(
            ColabSession(
                name=name,
                endpoint=endpoint,
                hardware=hardware,
                shape=shape,
                variant=variant,
                status=status,
                is_orphan=(name == "?"),
            )
        )
    return sessions


def parse_url_output(text: str) -> Optional[str]:
    """Extract the Colab browser URL from `colab url` output."""
    for line in text.splitlines():
        m = _URL_RE.search(line.strip())
        if m:
            return m.group(0)
    return None


def parse_nvidia_smi_csv(session: str, text: str) -> GpuInspectResult:
    """Parse CSV output of nvidia-smi query."""
    devices: List[GpuDeviceInfo] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[colab]") or "NVIDIA-SMI has failed" in line or "not found" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            name = parts[0]
            total_mb = int(float(parts[1]))
            used_mb = int(float(parts[2]))
            free_mb = int(float(parts[3]))
            util = int(float(parts[4])) if len(parts) > 4 and parts[4] not in ("", "[N/A]", "N/A") else None
            temp = int(float(parts[5])) if len(parts) > 5 and parts[5] not in ("", "[N/A]", "N/A") else None
            driver = parts[6] if len(parts) > 6 and parts[6] not in ("", "[N/A]", "N/A") else None
            devices.append(
                GpuDeviceInfo(
                    name=name,
                    memory_total_mb=total_mb,
                    memory_used_mb=used_mb,
                    memory_free_mb=free_mb,
                    utilization_gpu_pct=util,
                    temperature_c=temp,
                    driver_version=driver,
                )
            )
        except ValueError:
            continue
    return GpuInspectResult(
        session=session,
        has_gpu=bool(devices),
        devices=devices,
        raw_output=text.strip(),
    )


# ---------------------------------------------------------------------------
# Async CLI runner
# ---------------------------------------------------------------------------

class ColabCLIClient:
    """Async subprocess client around the `colab` CLI."""

    def __init__(self, colab_bin: Optional[str] = None) -> None:
        self.colab_bin = colab_bin or resolve_colab_bin()

    async def run(
        self,
        argv: List[str],
        *,
        stdin_text: Optional[str] = None,
        timeout: Optional[float] = 60.0,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> CommandResult:
        env = os.environ.copy()
        env.setdefault("NO_COLOR", "1")
        env.setdefault("TERM", "dumb")

        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )

        stdout_lines: List[str] = []
        stderr_lines: List[str] = []

        async def _drain(stream: Optional[asyncio.StreamReader], bucket: List[str]) -> None:
            if stream is None:
                return
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                bucket.append(text)
                if on_line is not None:
                    on_line(text)

        async def _feed_stdin() -> None:
            if proc.stdin is not None and stdin_text is not None:
                try:
                    proc.stdin.write(stdin_text.encode("utf-8"))
                    await proc.stdin.drain()
                except BrokenPipeError:
                    pass
                finally:
                    proc.stdin.close()

        coro = asyncio.gather(
            _feed_stdin(),
            _drain(proc.stdout, stdout_lines),
            _drain(proc.stderr, stderr_lines),
            proc.wait(),
        )
        try:
            if timeout is not None:
                await asyncio.wait_for(coro, timeout=timeout)
            else:
                await coro
        except asyncio.CancelledError:
            if proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            raise
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise ColabCLIError(
                f"Command timed out after {timeout}s: {' '.join(argv[:4])}",
                returncode=-1,
                stdout="\n".join(stdout_lines),
                stderr="\n".join(stderr_lines),
                error_code="timeout",
            )

        return CommandResult(
            argv=argv,
            returncode=proc.returncode or 0,
            stdout="\n".join(stdout_lines),
            stderr="\n".join(stderr_lines),
        )

    async def get_usage(self) -> UsageInfo:
        res = await self.run(build_usage_cmd(self.colab_bin), timeout=30.0)
        if res.returncode != 0:
            raise ColabCLIError(res.combined_output or "colab usage failed", res.returncode, res.stdout, res.stderr)
        return parse_usage_output(res.stdout)

    async def list_sessions(self) -> List[ColabSession]:
        sessions_res = await self.run(build_sessions_cmd(self.colab_bin), timeout=30.0)
        if sessions_res.returncode != 0:
            raise ColabCLIError(
                sessions_res.combined_output or "colab sessions failed",
                sessions_res.returncode,
                sessions_res.stdout,
                sessions_res.stderr,
            )
        sessions = parse_sessions_output(sessions_res.stdout)
        if not sessions:
            return []

        # Enrich with `colab status` (best effort, never fails listing)
        try:
            status_res = await self.run(build_status_cmd(colab_bin=self.colab_bin), timeout=20.0)
            if status_res.returncode == 0:
                statuses = {s.endpoint: s for s in parse_sessions_output(status_res.stdout)}
                for sess in sessions:
                    st = statuses.get(sess.endpoint)
                    if st:
                        sess.status = st.status
                        sess.last_execution = st.last_execution
        except Exception:
            pass
        return sessions

    async def create_session(
        self,
        *,
        session_name: str,
        accelerator_type: AcceleratorKind = "cpu",
        accelerator: Optional[str] = None,
        high_mem: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> CommandResult:
        argv = build_new_cmd(
            session=session_name,
            accelerator_type=accelerator_type,
            accelerator=accelerator,
            high_mem=high_mem,
            colab_bin=self.colab_bin,
        )
        res = await self.run(argv, timeout=180.0, on_line=on_line)
        if res.returncode != 0:
            raise ColabCLIError(res.combined_output or "colab new failed", res.returncode, res.stdout, res.stderr)
        return res

    async def stop_session(self, session: Optional[str] = None, *, all_sessions: bool = False) -> CommandResult:
        argv = build_stop_cmd(session=session, all_sessions=all_sessions, colab_bin=self.colab_bin)
        res = await self.run(argv, timeout=60.0)
        if res.returncode != 0:
            raise ColabCLIError(res.combined_output or "colab stop failed", res.returncode, res.stdout, res.stderr)
        return res

    async def get_url(self, session: str) -> Optional[str]:
        res = await self.run(build_url_cmd(session, colab_bin=self.colab_bin), timeout=20.0)
        if res.returncode != 0:
            raise ColabCLIError(res.combined_output or "colab url failed", res.returncode, res.stdout, res.stderr)
        return parse_url_output(res.stdout)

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
        """Pipe a bash script to `colab ssh -s <session> -- bash`."""
        argv = build_ssh_command_args(
            session,
            ["bash", "-s"],
            force=force,
            identity=identity,
            colab_bin=self.colab_bin,
        )
        res = await self.run(argv, stdin_text=script, timeout=timeout, on_line=on_line)
        if res.returncode != 0:
            raise ColabCLIError(res.combined_output or "Remote bash script failed", res.returncode, res.stdout, res.stderr)
        return res

    async def inspect_gpu(
        self,
        session: str,
        *,
        force: bool = False,
        identity: Optional[str] = None,
    ) -> GpuInspectResult:
        query_script = (
            "if command -v nvidia-smi >/dev/null 2>&1; then\n"
            "  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version "
            "--format=csv,noheader,nounits\n"
            "else\n"
            "  echo 'NO_GPU_FOUND'\n"
            "fi\n"
        )
        try:
            res = await self.run_remote_bash(session, query_script, force=force, identity=identity, timeout=45.0)
            return parse_nvidia_smi_csv(session, res.stdout)
        except ColabCLIError:
            # Fallback to `colab exec` if SSH slots are saturated (HTTP 429) or key is missing
            py_snippet = (
                "import shutil, subprocess\n"
                "if shutil.which('nvidia-smi'):\n"
                "    out = subprocess.run([\n"
                "        'nvidia-smi',\n"
                "        '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version',\n"
                "        '--format=csv,noheader,nounits',\n"
                "    ], capture_output=True, text=True)\n"
                "    print(out.stdout.strip() or out.stderr.strip())\n"
                "else:\n"
                "    print('NO_GPU_FOUND')\n"
            )
            res = await self.run(build_exec_cmd(session, timeout=30.0, colab_bin=self.colab_bin), stdin_text=py_snippet, timeout=45.0)
            if res.returncode != 0:
                raise ColabCLIError(res.combined_output or "GPU inspect failed", res.returncode, res.stdout, res.stderr)
            return parse_nvidia_smi_csv(session, res.stdout)

    async def adopt_session(
        self,
        endpoint: str,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Adopt a Colab Web UI / orphan runtime into google-colab-cli's local SessionStore.

        Returns ONLY safe metadata (`name`, `endpoint`, `hardware`, `shape`, `variant`,
        `already_managed`) and never exposes runtime proxy tokens or raw proxy URLs.
        """
        cleaned_endpoint = (endpoint or "").strip()
        if not cleaned_endpoint:
            raise ValueError("endpoint is required to adopt a Colab runtime.")

        cleaned_name: Optional[str] = None
        if name is not None and name.strip():
            cleaned_name = validate_session_name(name)

        colab_python = _resolve_colab_python(self.colab_bin)
        stdin_payload = json.dumps({"endpoint": cleaned_endpoint, "name": cleaned_name})
        res = await self.run(
            [colab_python, "-c", _ADOPT_SESSION_SCRIPT],
            stdin_text=stdin_payload,
            timeout=45.0,
        )

        # Parse JSON response from helper stdout (never expose raw proxy tokens/urls)
        parsed: Optional[Dict[str, Any]] = None
        for line in reversed(res.stdout.splitlines()):
            line_s = line.strip()
            if not line_s:
                continue
            try:
                candidate = json.loads(line_s)
                if isinstance(candidate, dict) and "ok" in candidate:
                    parsed = candidate
                    break
            except json.JSONDecodeError:
                continue

        if parsed is None:
            detail = (res.stderr or res.stdout or "Failed to adopt Colab runtime.").strip()
            raise ColabCLIError(
                detail,
                returncode=res.returncode or 1,
                stdout="",
                stderr="",
                error_code="adopt_failed",
            )

        if not parsed.get("ok"):
            err_msg = str(parsed.get("error") or "Failed to adopt Colab runtime.")
            err_code = str(parsed.get("error_code") or "adopt_failed")
            raise ColabCLIError(
                err_msg,
                returncode=res.returncode or 1,
                stdout="",
                stderr="",
                error_code=err_code,
            )

        # Return strictly whitelisted safe metadata fields only
        return {
            "name": str(parsed["name"]),
            "endpoint": str(parsed["endpoint"]),
            "hardware": str(parsed.get("hardware") or "CPU"),
            "shape": str(parsed.get("shape") or "STANDARD"),
            "variant": str(parsed.get("variant") or "DEFAULT"),
            "already_managed": bool(parsed.get("already_managed", False)),
        }
