"""Unit tests for vLLM & Ollama deployment script generators and secret handling."""

from backend.models import DeployConfig
from backend.scripts import (
    REMOTE_ENV_FILE,
    build_vllm_serve_args,
    generate_ollama_install_script,
    generate_ollama_launch_script,
    generate_preview_script,
    generate_remote_ready_script,
    generate_secret_env_script,
    generate_vllm_install_script,
    generate_vllm_launch_script,
    redact_secrets,
    resolve_ollama_context_length,
)


def test_vllm_serve_args_with_tool_calling_and_quantization():
    cfg = DeployConfig(
        engine="vllm",
        model_id="Qwen/Qwen2.5-14B-Instruct-AWQ",
        served_model_name="qwen14b",
        remote_port=8008,
        enable_auto_tool_choice=True,
        tool_call_parser="hermes",
        max_model_len=16384,
        gpu_memory_utilization=0.92,
        quantization="awq",
        dtype="half",
        extra_args="--enforce-eager --trust-remote-code",
    )
    args = build_vllm_serve_args(cfg)
    assert args[:7] == [
        "vllm",
        "serve",
        "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "--host",
        "127.0.0.1",
        "--port",
        "8008",
    ]
    assert "--served-model-name" in args and "qwen14b" in args
    assert "--enable-auto-tool-choice" in args
    assert "--tool-call-parser" in args and "hermes" in args
    assert "--max-model-len" in args and "16384" in args
    assert "--gpu-memory-utilization" in args and "0.92" in args
    assert "--quantization" in args and "awq" in args
    assert "--dtype" in args and "half" in args
    assert "--enforce-eager" in args
    assert "--trust-remote-code" in args


def test_vllm_launch_script_sources_env_file_without_inline_secrets():
    cfg = DeployConfig(engine="vllm", model_id="Qwen/Qwen2.5-7B-Instruct")
    script = generate_vllm_launch_script(cfg)
    assert f"source {REMOTE_ENV_FILE}" in script
    assert "nohup vllm serve Qwen/Qwen2.5-7B-Instruct" in script
    assert "--host 127.0.0.1 --port 8000" in script
    assert "HF_TOKEN=" not in script


def test_ollama_install_and_launch_scripts():
    install = generate_ollama_install_script()
    assert "https://ollama.com/install.sh" in install

    cfg = DeployConfig(engine="ollama", model_id="qwen3:8b")
    assert cfg.effective_remote_port() == 11434
    launch = generate_ollama_launch_script(cfg)
    assert "OLLAMA_HOST=127.0.0.1:11434" in launch
    assert "ollama serve" in launch
    assert "ollama pull qwen3:8b" in launch


def test_secret_env_script_and_redaction():
    secret = "hf_super_secret_token_987654"
    env_script = generate_secret_env_script(
        hf_token=secret,
        hf_endpoint="https://hf-mirror.com",
    )
    assert "umask 077" in env_script
    assert f"chmod 600 {REMOTE_ENV_FILE}" in env_script
    assert f"export HF_TOKEN={secret}" in env_script
    assert "export HF_ENDPOINT=https://hf-mirror.com" in env_script

    # Preview script must NEVER embed actual secret values
    preview = generate_preview_script(
        DeployConfig(engine="vllm", model_id="meta-llama/Llama-3.1-8B-Instruct"),
        has_hf_token=True,
        hf_endpoint="https://hf-mirror.com",
    )
    assert secret not in preview
    assert "HF_TOKEN=<configured>" in preview
    assert "HF_ENDPOINT=https://hf-mirror.com" in preview

    # Redaction defense-in-depth
    noisy = f"Downloading model with bearer {secret} failed"
    cleaned = redact_secrets(noisy, [secret])
    assert secret not in cleaned
    assert "***REDACTED***" in cleaned


def test_vllm_install_and_ready_scripts():
    install = generate_vllm_install_script()
    assert "uv pip install --system" in install
    ready = generate_remote_ready_script(8000, timeout_seconds=120)
    assert "http://127.0.0.1:8000/v1/models" in ready
    assert "120" in ready
    assert "--noproxy '*'" in ready
    assert "NO_PROXY=" in ready
    # Regression guard: `2>/dev/null >&2` sends stdout to /dev/null and hides all logs!
    assert "2>/dev/null >&2" not in ready
    assert "Key Error Lines" in ready


def test_launch_scripts_use_setsid_disown_and_noproxy():
    vllm_launch = generate_vllm_launch_script(DeployConfig(engine="vllm", model_id="Qwen/Qwen2.5-7B-Instruct"))
    assert "setsid nohup" in vllm_launch
    assert "disown" in vllm_launch
    assert "</dev/null" in vllm_launch

    ollama_launch = generate_ollama_launch_script(DeployConfig(engine="ollama", model_id="qwen3:8b"))
    assert "setsid nohup" in ollama_launch
    assert "disown" in ollama_launch
    assert "--noproxy '*'" in ollama_launch
    assert 'kill -0 "$SERVER_PID"' in ollama_launch
    assert "2>/dev/null >&2" not in ollama_launch


def test_remote_ready_script_real_bash_early_crash_surfaces_oom_and_tail(tmp_path):
    """Execute the generated ready script under bash against a dead PID and buried OOM log."""
    import os
    import subprocess
    import time

    from backend.scripts import REMOTE_LOG_FILE, REMOTE_PID_FILE

    pid_file = tmp_path / "server.pid"
    log_file = tmp_path / "server.log"
    models_file = tmp_path / "models.json"

    # Spawn a short-lived process and wait for it so its PID is guaranteed dead
    dead_proc = subprocess.Popen(["true"])
    dead_proc.wait()
    pid_file.write_text(f"{dead_proc.pid}\n", encoding="utf-8")

    # Simulate a 300-line vLLM log where torch.OutOfMemoryError is 150 lines above the end
    log_lines = [
        "(APIServer pid=1589) INFO starting vLLM",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1002.00 MiB. GPU 0 has a total capacity of 14.56 GiB",
    ]
    log_lines.extend([f"  File \"/usr/local/lib/python3.13/vllm/frame_{i}.py\", line {i}, in run" for i in range(150)])
    log_lines.append("RuntimeError: Engine core initialization failed. See root cause above.")
    log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    script = generate_remote_ready_script(59999, timeout_seconds=30)
    script = (
        script.replace(REMOTE_PID_FILE, str(pid_file))
        .replace(REMOTE_LOG_FILE, str(log_file))
        .replace("/tmp/colab_wb_models.json", str(models_file))
    )

    started = time.monotonic()
    res = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, timeout=15)
    elapsed = time.monotonic() - started

    assert res.returncode == 1
    assert elapsed < 10.0, f"Expected early crash detection, took {elapsed:.1f}s"
    assert "exited prematurely" in res.stderr
    assert "=== Key Error Lines" in res.stderr
    assert "torch.OutOfMemoryError: CUDA out of memory" in res.stderr
    assert "=== Last 120 lines" in res.stderr
    assert "RuntimeError: Engine core initialization failed" in res.stderr


def test_remote_ready_script_real_bash_bypasses_broken_proxy(tmp_path):
    """Ensure local 127.0.0.1 readiness probe succeeds even when HTTP_PROXY points to a dead proxy."""
    import http.server
    import os
    import subprocess
    import threading

    from backend.scripts import REMOTE_LOG_FILE, REMOTE_PID_FILE

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                body = b'{"object":"list","data":[{"id":"demo-model"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        pid_file = tmp_path / "server.pid"
        log_file = tmp_path / "server.log"
        models_file = tmp_path / "models.json"
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        log_file.write_text("server starting\n", encoding="utf-8")

        script = generate_remote_ready_script(port, timeout_seconds=15)
        script = (
            script.replace(REMOTE_PID_FILE, str(pid_file))
            .replace(REMOTE_LOG_FILE, str(log_file))
            .replace("/tmp/colab_wb_models.json", str(models_file))
        )

        env = os.environ.copy()
        env["http_proxy"] = "http://127.0.0.1:1"
        env["HTTP_PROXY"] = "http://127.0.0.1:1"
        env["all_proxy"] = "http://127.0.0.1:1"
        env["ALL_PROXY"] = "http://127.0.0.1:1"

        res = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, env=env, timeout=15)
        assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
        assert "Remote OpenAI API is READY!" in res.stdout
        assert "demo-model" in res.stdout
    finally:
        server.shutdown()
        server.server_close()


def test_ollama_context_resolution_and_launch_script_optimizations():
    cfg = DeployConfig(engine="ollama", model_id="hermes3:8b")

    # T4 (14.5 GiB) + 8B (5.5 GiB): headroom 7.5 GiB -> 32768 ctx
    assert resolve_ollama_context_length(cfg, gpu_vram_gb=14.5, model_vram_gb=5.5) == 32768
    # T4 (14.5 GiB) + 14B (10.5 GiB): headroom 2.5 GiB -> 16384 ctx (avoids CPU offload)
    assert resolve_ollama_context_length(cfg, gpu_vram_gb=14.5, model_vram_gb=10.5) == 16384
    # L4 (22.5 GiB) + 8B (5.5 GiB): headroom 15.5 GiB -> 65536 ctx
    assert resolve_ollama_context_length(cfg, gpu_vram_gb=22.5, model_vram_gb=5.5) == 65536
    # L4 (22.5 GiB) + 27B (19 GiB): headroom 2.0 GiB -> 8192 ctx (avoids CPU offload)
    assert resolve_ollama_context_length(cfg, gpu_vram_gb=22.5, model_vram_gb=19.0) == 8192
    # A100 (39.5 GiB) + 32B (24 GiB): headroom 14.0 GiB -> 65536 ctx
    assert resolve_ollama_context_length(cfg, gpu_vram_gb=39.5, model_vram_gb=24.0) == 65536

    # Explicit max_model_len always wins
    cfg_explicit = DeployConfig(engine="ollama", model_id="hermes3:8b", max_model_len=65536)
    assert resolve_ollama_context_length(cfg_explicit, gpu_vram_gb=14.5, model_vram_gb=5.5) == 65536

    launch = generate_ollama_launch_script(cfg, gpu_vram_gb=14.5, model_vram_gb=5.5)
    assert 'OLLAMA_FLASH_ATTENTION="1"' in launch
    assert 'OLLAMA_KV_CACHE_TYPE="q8_0"' in launch
    assert 'OLLAMA_KEEP_ALIVE=60m' in launch
    assert 'OLLAMA_CONTEXT_LENGTH="32768"' in launch
    assert "/api/generate" in launch
    assert '"num_predict": 1' in launch
    assert "ollama ps" in launch
    assert "offloaded model layers to CPU" in launch
    assert "`ollama ps`" not in launch


def test_ollama_launch_script_real_bash_detects_cpu_offload_warning(tmp_path):
    """Execute the generated Ollama launch script against a fake ollama binary reporting CPU offload."""
    import http.server
    import os
    import stat
    import subprocess
    import threading

    from backend.scripts import REMOTE_LOG_FILE, REMOTE_PID_FILE

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/tags":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models":[]}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if self.path == "/api/generate":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"response":"ok","done":true}')
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        fake_ollama = fake_bin / "ollama"
        fake_ollama.write_text(
            "#!/usr/bin/env bash\n"
            "case \"$1\" in\n"
            "  serve) sleep 5 ;;\n"
            "  pull) echo 'pulling ok' ;;\n"
            "  ps) printf '%s\\n' 'NAME\tID\tSIZE\tPROCESSOR\tUNTIL' 'hermes3:8b\tabc\t16 GB\t45%/55% CPU/GPU\t59 minutes from now' ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        fake_ollama.chmod(fake_ollama.stat().st_mode | stat.S_IEXEC)

        pid_file = tmp_path / "ollama.pid"
        log_file = tmp_path / "ollama.log"
        cfg = DeployConfig(engine="ollama", model_id="hermes3:8b", remote_port=port)
        script = generate_ollama_launch_script(cfg, gpu_vram_gb=14.5, model_vram_gb=5.5)
        script = (
            script.replace(REMOTE_PID_FILE, str(pid_file))
            .replace(REMOTE_LOG_FILE, str(log_file))
            .replace('pkill -f "vllm serve" 2>/dev/null || true', "true")
            .replace('pkill -f "ollama serve" 2>/dev/null || true', "true")
        )

        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        res = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, env=env, timeout=15)
        assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
        assert "Ollama model warm-up complete." in res.stdout
        assert "45%/55% CPU/GPU" in res.stdout
        assert "WARNING: Ollama offloaded model layers to CPU!" in res.stdout
    finally:
        server.shutdown()
        server.server_close()
