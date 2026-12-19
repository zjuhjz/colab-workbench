"""Remote bash deployment script generators for vLLM and Ollama on Colab VMs."""

from __future__ import annotations

import json
import shlex
from typing import Iterable, List, Optional

from backend.models import DeployConfig

REMOTE_ENV_FILE = "/tmp/.colab_wb_env"
REMOTE_PID_FILE = "/tmp/colab_wb_server.pid"
REMOTE_LOG_FILE = "/tmp/colab_wb_server.log"
DEFAULT_OLLAMA_KEEP_ALIVE = "60m"
DEFAULT_OLLAMA_CONTEXT_LENGTH = 32768


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace any configured secret values in text with '***REDACTED***'."""
    redacted = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            redacted = redacted.replace(secret, "***REDACTED***")
    return redacted


def generate_secret_env_script(
    *,
    hf_token: Optional[str] = None,
    hf_endpoint: Optional[str] = None,
) -> str:
    """Generate a silent bash script writing secrets to chmod 600 REMOTE_ENV_FILE.

    Never echoes secrets to stdout/stderr; intended only for stdin execution over SSH.
    """
    lines = [
        "set -euo pipefail",
        "umask 077",
        f"cat <<'__COLAB_WB_ENV_EOF__' > {REMOTE_ENV_FILE}",
    ]
    if hf_token:
        lines.append(f"export HF_TOKEN={shlex.quote(hf_token)}")
        lines.append(f"export HUGGING_FACE_HUB_TOKEN={shlex.quote(hf_token)}")
    if hf_endpoint:
        lines.append(f"export HF_ENDPOINT={shlex.quote(hf_endpoint)}")
    lines.append("__COLAB_WB_ENV_EOF__")
    lines.append(f"chmod 600 {REMOTE_ENV_FILE}")
    lines.append("echo '[workbench] Remote runtime environment configured (0600).'")
    return "\n".join(lines) + "\n"


def generate_gpu_inspect_script() -> str:
    """Inspect GPU, RAM, disk, and Python/CUDA environment on Colab VM."""
    return """set -euo pipefail
echo "=== Hardware & Environment Inspection ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version --format=csv,noheader
else
  echo "[workbench] No NVIDIA GPU detected (CPU/TPU runtime)."
fi
echo "RAM:"
free -h | awk 'NR==1 || NR==2 {print}'
echo "Disk (/content):"
df -h /content | awk 'NR==1 || NR==2 {print}'
"""


def generate_vllm_install_script() -> str:
    """Install vLLM on Colab VM using uv (fast) with pip fallback."""
    return """set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
if command -v vllm >/dev/null 2>&1; then
  echo "[workbench] vLLM already installed: $(vllm --version 2>/dev/null || echo 'available')"
  exit 0
fi

echo "[workbench] Installing uv for fast package installation..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[workbench] Installing vllm (this may take 1-3 minutes on a fresh Colab VM)..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --system --upgrade vllm
else
  pip install -q --upgrade vllm
fi
echo "[workbench] vLLM installed: $(vllm --version 2>/dev/null || echo 'ready')"
"""


def build_vllm_serve_args(config: DeployConfig) -> List[str]:
    """Build exact argv list for `vllm serve`."""
    remote_port = config.effective_remote_port()
    args: List[str] = [
        "vllm",
        "serve",
        config.model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(remote_port),
        "--gpu-memory-utilization",
        f"{config.gpu_memory_utilization:.2f}",
    ]
    if config.served_model_name and config.served_model_name.strip():
        args.extend(["--served-model-name", config.served_model_name.strip()])
    if config.max_model_len:
        args.extend(["--max-model-len", str(config.max_model_len)])
    if config.quantization and config.quantization.strip():
        args.extend(["--quantization", config.quantization.strip()])
    if config.dtype and config.dtype.strip() and config.dtype.strip() != "auto":
        args.extend(["--dtype", config.dtype.strip()])
    if config.enable_auto_tool_choice:
        args.append("--enable-auto-tool-choice")
    if config.tool_call_parser and config.tool_call_parser.strip():
        args.extend(["--tool-call-parser", config.tool_call_parser.strip()])
    if config.extra_args and config.extra_args.strip():
        args.extend(shlex.split(config.extra_args.strip()))
    return args


def generate_vllm_launch_script(config: DeployConfig) -> str:
    """Generate a detached bash launcher for `vllm serve` reading secrets from REMOTE_ENV_FILE."""
    cmd_str = shlex.join(build_vllm_serve_args(config))
    return f"""set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
if [ -f {REMOTE_ENV_FILE} ]; then
  set -a
  source {REMOTE_ENV_FILE}
  set +a
fi

# Stop any previous workbench-managed server cleanly
if [ -f {REMOTE_PID_FILE} ]; then
  OLD_PID="$(cat {REMOTE_PID_FILE} 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[workbench] Stopping previous server PID $OLD_PID..."
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
  fi
fi
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "ollama serve" 2>/dev/null || true
sleep 1

echo "[workbench] Launching vLLM server in background..."
echo "[workbench] Command: {cmd_str}"
if command -v setsid >/dev/null 2>&1; then
  setsid nohup {cmd_str} </dev/null > {REMOTE_LOG_FILE} 2>&1 &
else
  nohup {cmd_str} </dev/null > {REMOTE_LOG_FILE} 2>&1 &
fi
SERVER_PID=$!
disown "$SERVER_PID" 2>/dev/null || true
echo "$SERVER_PID" > {REMOTE_PID_FILE}
echo "[workbench] vLLM started (PID=$SERVER_PID), logs at {REMOTE_LOG_FILE}"
"""


def generate_ollama_install_script() -> str:
    """Install Ollama on Colab VM if not already installed."""
    return """set -euo pipefail
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_VER="$(ollama --version 2>&1 | grep -vi 'could not connect' | tail -n 1 || true)"
  echo "[workbench] Ollama already installed: ${OLLAMA_VER:-available}"
  exit 0
fi

echo "[workbench] Installing Ollama..."
if ! command -v zstd >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq zstd pciutils >/dev/null 2>&1 || true
fi
curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_VER="$(ollama --version 2>&1 | grep -vi 'could not connect' | tail -n 1 || true)"
echo "[workbench] Ollama installed: ${OLLAMA_VER:-ready}"
"""


def resolve_ollama_context_length(
    config: DeployConfig,
    *,
    gpu_vram_gb: Optional[float] = None,
    model_vram_gb: Optional[float] = None,
) -> int:
    """Choose a safe OLLAMA_CONTEXT_LENGTH fitting GPU VRAM (with Flash Attention + q8_0 KV cache).

    Prevents Ollama's tiny 2048 default from silently truncating Hermes system prompts/tools,
    while avoiding oversized KV cache allocations that force silent CPU layer offloading.
    """
    if config.max_model_len and config.max_model_len > 0:
        return int(config.max_model_len)

    if gpu_vram_gb is not None and gpu_vram_gb > 0 and model_vram_gb is not None and model_vram_gb > 0:
        headroom_gb = gpu_vram_gb - model_vram_gb - 1.5
        if headroom_gb >= 12.0:
            return 65536
        if headroom_gb >= 5.0:
            return 32768
        if headroom_gb >= 2.5:
            return 16384
        return 8192

    if gpu_vram_gb is not None and gpu_vram_gb >= 35.0:
        return 65536

    return DEFAULT_OLLAMA_CONTEXT_LENGTH


def generate_ollama_launch_script(
    config: DeployConfig,
    *,
    gpu_vram_gb: Optional[float] = None,
    model_vram_gb: Optional[float] = None,
) -> str:
    """Start `ollama serve` on 127.0.0.1:<remote_port>, pull model, warm it up, and verify GPU placement."""
    remote_port = config.effective_remote_port()
    quoted_model = shlex.quote(config.model_id)
    ollama_host = f"127.0.0.1:{remote_port}"
    ctx_len = resolve_ollama_context_length(
        config,
        gpu_vram_gb=gpu_vram_gb,
        model_vram_gb=model_vram_gb,
    )
    warmup_payload = json.dumps(
        {
            "model": config.model_id,
            "prompt": "hi",
            "stream": False,
            "keep_alive": DEFAULT_OLLAMA_KEEP_ALIVE,
            "options": {"num_predict": 1},
        },
        ensure_ascii=False,
    )
    quoted_warmup_payload = shlex.quote(warmup_payload)
    return f"""set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if [ -f {REMOTE_ENV_FILE} ]; then
  set -a
  source {REMOTE_ENV_FILE}
  set +a
fi

if [ -f {REMOTE_PID_FILE} ]; then
  OLD_PID="$(cat {REMOTE_PID_FILE} 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[workbench] Stopping previous server PID $OLD_PID..."
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
  fi
fi
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "ollama serve" 2>/dev/null || true
sleep 1

export NO_PROXY="127.0.0.1,localhost${{NO_PROXY:+,$NO_PROXY}}"
export no_proxy="127.0.0.1,localhost${{no_proxy:+,$no_proxy}}"
export OLLAMA_HOST={shlex.quote(ollama_host)}
export OLLAMA_KEEP_ALIVE={shlex.quote(DEFAULT_OLLAMA_KEEP_ALIVE)}
export OLLAMA_FLASH_ATTENTION="1"
export OLLAMA_KV_CACHE_TYPE="q8_0"
export OLLAMA_CONTEXT_LENGTH="{ctx_len}"
echo "[workbench] Launching Ollama daemon on $OLLAMA_HOST (ctx={ctx_len}, flash_attn=1, kv_cache=q8_0, keep_alive={DEFAULT_OLLAMA_KEEP_ALIVE})..."
if command -v setsid >/dev/null 2>&1; then
  setsid nohup env OLLAMA_HOST={shlex.quote(ollama_host)} OLLAMA_KEEP_ALIVE={shlex.quote(DEFAULT_OLLAMA_KEEP_ALIVE)} OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" OLLAMA_CONTEXT_LENGTH="{ctx_len}" ollama serve </dev/null > {REMOTE_LOG_FILE} 2>&1 &
else
  nohup env OLLAMA_HOST={shlex.quote(ollama_host)} OLLAMA_KEEP_ALIVE={shlex.quote(DEFAULT_OLLAMA_KEEP_ALIVE)} OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" OLLAMA_CONTEXT_LENGTH="{ctx_len}" ollama serve </dev/null > {REMOTE_LOG_FILE} 2>&1 &
fi
SERVER_PID=$!
disown "$SERVER_PID" 2>/dev/null || true
echo "$SERVER_PID" > {REMOTE_PID_FILE}

echo "[workbench] Waiting for Ollama daemon..."
OLLAMA_READY=0
for i in $(seq 1 30); do
  if curl -sf --noproxy '*' --max-time 3 "http://{ollama_host}/api/tags" >/dev/null 2>&1; then
    OLLAMA_READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[workbench] ERROR: Ollama daemon (PID=$SERVER_PID) exited prematurely!" >&2
    if [ -f {REMOTE_LOG_FILE} ]; then
      echo "=== Last 60 lines of {REMOTE_LOG_FILE} ===" >&2
      tail -n 60 {REMOTE_LOG_FILE} >&2 || true
    fi
    exit 1
  fi
  sleep 1
done
if [ "$OLLAMA_READY" -ne 1 ]; then
  echo "[workbench] ERROR: Ollama daemon did not respond on http://{ollama_host}/api/tags within 30s." >&2
  if [ -f {REMOTE_LOG_FILE} ]; then
    echo "=== Last 60 lines of {REMOTE_LOG_FILE} ===" >&2
    tail -n 60 {REMOTE_LOG_FILE} >&2 || true
  fi
  exit 1
fi

echo "[workbench] Pulling Ollama model: {config.model_id} ..."
OLLAMA_HOST={shlex.quote(ollama_host)} ollama pull {quoted_model}
echo "[workbench] Warming up model into GPU VRAM (eliminates first-request cold-start hang)..."
if curl -sf --noproxy '*' --max-time 240 -X POST "http://{ollama_host}/api/generate" -H "Content-Type: application/json" -d {quoted_warmup_payload} >/dev/null 2>&1; then
  echo "[workbench] Ollama model warm-up complete."
else
  echo "[workbench] ⚠️ Warm-up request did not complete within 240s; first chat request may take longer or hit VRAM limits."
fi
echo "[workbench] Checking Ollama GPU/CPU placement (ollama ps):"
OLLAMA_PS_OUT="$(OLLAMA_HOST={shlex.quote(ollama_host)} ollama ps 2>&1 || true)"
printf '%s\n' "$OLLAMA_PS_OUT"
if printf '%s\n' "$OLLAMA_PS_OUT" | grep -E -i '[0-9]+%[[:space:]]*CPU|CPU/GPU' >/dev/null 2>&1; then
  echo "[workbench] ⚠️ WARNING: Ollama offloaded model layers to CPU! Inference on Colab CPU will be extremely slow (minutes per reply) and may appear hung. Use a smaller model, lower context length, or upgrade GPU (L4/A100)."
elif printf '%s\n' "$OLLAMA_PS_OUT" | grep -E -i '100%[[:space:]]*GPU' >/dev/null 2>&1; then
  echo "[workbench] ✅ Ollama model confirmed 100% GPU resident."
fi
echo "[workbench] Ollama model ready: {config.model_id}"
"""


def generate_remote_ready_script(remote_port: int, timeout_seconds: int = 360) -> str:
    """Wait until remote http://127.0.0.1:<remote_port>/v1/models responds HTTP 200."""
    return f"""set -euo pipefail
export NO_PROXY="127.0.0.1,localhost${{NO_PROXY:+,$NO_PROXY}}"
export no_proxy="127.0.0.1,localhost${{no_proxy:+,$no_proxy}}"
URL="http://127.0.0.1:{remote_port}/v1/models"
echo "[workbench] Waiting for OpenAI API at $URL (timeout: {timeout_seconds}s)..."
START_TS=$(date +%s)
DEADLINE=$(( START_TS + {timeout_seconds} ))
LAST_LOG_LINES=0
LAST_HEARTBEAT_TS=$START_TS

dump_server_diagnostics() {{
  if [ -f {REMOTE_LOG_FILE} ]; then
    KEY_ERRORS="$(grep -E -i '(OutOfMemoryError|CUDA out of memory|memory allocation failed with OOM|No available memory for the cache blocks|Free memory on device|GatedRepoError|RepositoryNotFoundError|401 Client Error|403 Client Error|404 Client Error|ModuleNotFoundError|ImportError|ValueError:|RuntimeError:|OSError:|FATAL|unrecognized arguments)' {REMOTE_LOG_FILE} 2>/dev/null | tail -n 20 || true)"
    if [ -n "$KEY_ERRORS" ]; then
      echo "=== Key Error Lines from {REMOTE_LOG_FILE} ===" >&2
      printf '%s\n' "$KEY_ERRORS" >&2
    fi
    echo "=== Last 120 lines of {REMOTE_LOG_FILE} ===" >&2
    tail -n 120 {REMOTE_LOG_FILE} >&2 || true
  else
    echo "[workbench] Remote log file {REMOTE_LOG_FILE} not found." >&2
  fi
}}

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if curl -sf --noproxy '*' --max-time 5 "$URL" >/tmp/colab_wb_models.json 2>/dev/null; then
    echo "[workbench] Remote OpenAI API is READY!"
    cat /tmp/colab_wb_models.json
    echo ""
    exit 0
  fi

  # Stream incremental progress from server log without dropping chunks
  if [ -f {REMOTE_LOG_FILE} ]; then
    CUR_LINES=$(wc -l < {REMOTE_LOG_FILE} 2>/dev/null | tr -d '[:space:]' || echo 0)
    if [ -n "$CUR_LINES" ] && [ "$CUR_LINES" -gt "$LAST_LOG_LINES" ]; then
      NEXT_END=$(( LAST_LOG_LINES + 40 ))
      if [ "$NEXT_END" -gt "$CUR_LINES" ]; then
        NEXT_END=$CUR_LINES
      fi
      sed -n "$((LAST_LOG_LINES + 1)),${{NEXT_END}}p" {REMOTE_LOG_FILE} 2>/dev/null || true
      LAST_LOG_LINES=$NEXT_END
      LAST_HEARTBEAT_TS=$(date +%s)
    fi
  fi

  if [ -f {REMOTE_PID_FILE} ]; then
    PID="$(cat {REMOTE_PID_FILE} 2>/dev/null | tr -d '[:space:]' || true)"
    if [ -n "$PID" ] && ! kill -0 "$PID" 2>/dev/null; then
      sleep 1
      echo "[workbench] ERROR: Model server process (PID=$PID) exited prematurely!" >&2
      dump_server_diagnostics
      exit 1
    fi
  fi

  NOW_TS=$(date +%s)
  if [ $(( NOW_TS - LAST_HEARTBEAT_TS )) -ge 15 ]; then
    ELAPSED=$(( NOW_TS - START_TS ))
    LAST_LINE=""
    if [ -f {REMOTE_LOG_FILE} ]; then
      LAST_LINE="$(tail -n 5 {REMOTE_LOG_FILE} 2>/dev/null | tr '\\r' '\\n' | awk 'NF {{line=$0}} END {{print substr(line, 1, 180)}}' || true)"
    fi
    if [ -n "$LAST_LINE" ]; then
      echo "[workbench] Still waiting (${{ELAPSED}}s / {timeout_seconds}s)... latest: $LAST_LINE"
    else
      echo "[workbench] Still waiting for $URL (${{ELAPSED}}s / {timeout_seconds}s)..."
    fi
    LAST_HEARTBEAT_TS=$NOW_TS
  fi

  sleep 3
done

echo "[workbench] ERROR: Timed out waiting for $URL after {timeout_seconds}s." >&2
if [ -f {REMOTE_PID_FILE} ]; then
  PID="$(cat {REMOTE_PID_FILE} 2>/dev/null | tr -d '[:space:]' || true)"
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    echo "[workbench] Server process (PID=$PID) is still running (may still be downloading weights or compiling)." >&2
  elif [ -n "$PID" ]; then
    echo "[workbench] Server process (PID=$PID) is no longer running." >&2
  fi
fi
dump_server_diagnostics
exit 1
"""


def generate_preview_script(config: DeployConfig, *, has_hf_token: bool = False, hf_endpoint: Optional[str] = None) -> str:
    """Build a safe human-readable preview of the deployment script (never contains real secrets)."""
    sections = [
        "#!/usr/bin/env bash",
        "# Generated by Colab LLM Workbench (Preview — secrets are injected silently at runtime)",
        f"# Engine: {config.engine} | Model: {config.model_id} | Remote Port: {config.effective_remote_port()}",
    ]
    if has_hf_token or hf_endpoint:
        sections.append(
            f"# Runtime env: HF_TOKEN={'<configured>' if has_hf_token else '<not set>'}, "
            f"HF_ENDPOINT={hf_endpoint or '<default>'}"
        )
    if config.engine == "vllm":
        sections.append("\n# --- Step 1: Install vLLM ---")
        sections.append(generate_vllm_install_script().strip())
        sections.append("\n# --- Step 2: Launch vLLM Server ---")
        sections.append(generate_vllm_launch_script(config).strip())
    else:
        sections.append("\n# --- Step 1: Install Ollama ---")
        sections.append(generate_ollama_install_script().strip())
        sections.append("\n# --- Step 2: Launch Ollama & Pull Model ---")
        sections.append(generate_ollama_launch_script(config).strip())
    sections.append("\n# --- Step 3: Wait for Remote /v1/models Ready ---")
    sections.append(generate_remote_ready_script(config.effective_remote_port()).strip())
    return "\n".join(sections) + "\n"


def generate_tail_server_log_script(lines: int = 80) -> str:
    return (
        f"if [ -f {REMOTE_PID_FILE} ]; then "
        f"PID=\"$(cat {REMOTE_PID_FILE} 2>/dev/null | tr -d '[:space:]' || true)\"; "
        f"if [ -n \"$PID\" ] && kill -0 \"$PID\" 2>/dev/null; then "
        f"echo \"[workbench] Remote server PID=$PID is RUNNING.\"; "
        f"elif [ -n \"$PID\" ]; then "
        f"echo \"[workbench] Remote server PID=$PID has EXITED.\"; fi; fi\n"
        f"if [ -f {REMOTE_LOG_FILE} ]; then tail -n {int(lines)} {REMOTE_LOG_FILE}; "
        f"else echo '[workbench] Log file {REMOTE_LOG_FILE} not found yet.'; fi\n"
    )
