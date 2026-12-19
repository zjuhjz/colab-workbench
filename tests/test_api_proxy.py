"""API, Deploy pipeline, and /v1/* OpenAI reverse proxy tests (fully mocked, no billable Colab calls)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, List, Optional

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from backend.colab_cli import CommandResult
from backend.config import SecretsManager
from backend.main import create_app
from backend.models import (
    ColabSession,
    DeploymentRecord,
    GpuDeviceInfo,
    GpuInspectResult,
    TunnelInfo,
    UsageInfo,
)
from backend.state_store import StateStore


class FakeColabClient:
    def __init__(self, sessions: Optional[List[ColabSession]] = None) -> None:
        self.colab_bin = "/mock/bin/colab"
        self._sessions = list(sessions or [])
        self.calls: List[tuple[str, Any]] = []

    async def get_usage(self) -> UsageInfo:
        self.calls.append(("usage", None))
        return UsageInfo(balance=1234.56, usage_rate_hourly=1.96, active_assignments=len(self._sessions))

    async def list_sessions(self) -> List[ColabSession]:
        self.calls.append(("sessions", None))
        return list(self._sessions)

    async def create_session(self, *, session_name: str, accelerator_type: str = "cpu", accelerator: Optional[str] = None, high_mem: bool = False, on_line=None):
        self.calls.append(("new", (session_name, accelerator_type, accelerator, high_mem)))
        self._sessions.append(
            ColabSession(
                name=session_name,
                endpoint=f"m-s-{session_name}",
                hardware=(accelerator or "CPU").upper(),
                shape="HIGHMEM" if high_mem else "STANDARD",
                variant=accelerator_type.upper() if accelerator_type != "cpu" else "DEFAULT",
                status="IDLE",
            )
        )
        if on_line:
            on_line(f"[colab] Session '{session_name}' READY.")
        return CommandResult(argv=["colab", "new"], returncode=0, stdout="[colab] Session READY.", stderr="")

    async def stop_session(self, session: Optional[str] = None, *, all_sessions: bool = False):
        self.calls.append(("stop", (session, all_sessions)))
        if all_sessions:
            self._sessions.clear()
        else:
            self._sessions = [s for s in self._sessions if s.name != session and s.endpoint != session]
        return CommandResult(argv=["colab", "stop"], returncode=0, stdout="[colab] Session terminated.", stderr="")

    async def get_url(self, session: str) -> str:
        return f"https://colab.research.google.com/notebooks/empty.ipynb?dbu=%2Ftun%2Fm%2Fm-s-{session}"

    async def inspect_gpu(self, session: str, *, force: bool = False, identity: Optional[str] = None) -> GpuInspectResult:
        return GpuInspectResult(
            session=session,
            has_gpu=True,
            devices=[
                GpuDeviceInfo(
                    name="Tesla T4",
                    memory_total_mb=15360,
                    memory_used_mb=512,
                    memory_free_mb=14848,
                    utilization_gpu_pct=5,
                    temperature_c=42,
                    driver_version="535.104",
                )
            ],
            raw_output="Tesla T4, 15360, 512, 14848, 5, 42, 535.104",
        )

    async def run_remote_bash(self, session: str, script: str, *, force: bool = False, identity=None, timeout=60.0, on_line=None):
        self.calls.append(("remote_bash", (session, script[:60])))
        if on_line:
            on_line("[workbench] ok")
        return CommandResult(argv=["colab", "ssh"], returncode=0, stdout="[workbench] ok\n", stderr="")


class FakeTunnelManager:
    def __init__(self) -> None:
        self.tunnels: dict[str, TunnelInfo] = {}

    def list_tunnels(self) -> dict[str, TunnelInfo]:
        return dict(self.tunnels)

    def get_tunnel(self, session_name: str) -> Optional[TunnelInfo]:
        return self.tunnels.get(session_name)

    def active_local_ports(self) -> set[int]:
        return {t.local_port for t in self.tunnels.values() if t.status == "connected"}

    async def start_tunnel(self, *, session_name: str, local_port: int, remote_port: int, force: bool = False, identity=None, startup_wait_seconds=1.0) -> TunnelInfo:
        info = TunnelInfo(
            session_name=session_name,
            local_port=local_port,
            remote_port=remote_port,
            status="connected",
            pid=99999,
            force=force,
            logs=[f"[tunnel] connected :{local_port} -> :{remote_port}"],
        )
        self.tunnels[session_name] = info
        return info

    async def stop_tunnel(self, session_name: str) -> Optional[TunnelInfo]:
        t = self.tunnels.pop(session_name, None)
        if t:
            t.status = "stopped"
        return t

    async def stop_all(self) -> None:
        self.tunnels.clear()


def _make_mock_upstream_client() -> httpx.AsyncClient:
    """MockTransport simulating a remote vLLM OpenAI-compatible server on 127.0.0.1:18001 and :18002."""

    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        path = request.url.path

        if path == "/v1/models":
            model_id = "Qwen/Qwen2.5-7B-Instruct" if port == 18001 else "qwen3:8b"
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": model_id, "object": "model"}]},
            )

        if path == "/v1/chat/completions":
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("stream"):
                chunks = [
                    b'data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello "}}]}\n\n',
                    b'data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Colab!"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]

                class _Stream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        for c in chunks:
                            yield c

                    async def aclose(self):
                        pass

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream; charset=utf-8"},
                    stream=_Stream(),
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Reply from port {port}"}}],
                },
            )

        return httpx.Response(404, json={"error": {"message": "not found"}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_core_endpoints_and_billing_guard(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient()
    tunnels = FakeTunnelManager()
    mock_http = _make_mock_upstream_client()

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
        http_client=mock_http,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # Health & Catalog
        r = await ac.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r = await ac.get("/api/catalog")
        assert r.status_code == 200
        assert len(r.json()["accelerators"]) >= 6
        assert len(r.json()["presets"]) >= 8

        # Usage
        r = await ac.get("/api/colab/usage")
        assert r.status_code == 200
        assert r.json()["balance"] == pytest.approx(1234.56)

        # Provision refuses without confirm_billing=True
        r = await ac.post(
            "/api/colab/sessions",
            json={"session_name": "test-t4", "accelerator_type": "gpu", "accelerator": "T4", "confirm_billing": False},
        )
        assert r.status_code == 400

        # Provision succeeds with confirm_billing=True
        r = await ac.post(
            "/api/colab/sessions",
            json={"session_name": "test-t4", "accelerator_type": "gpu", "accelerator": "T4", "confirm_billing": True},
        )
        assert r.status_code == 200
        assert r.json()["session_name"] == "test-t4"

        # Tunnel refuses unknown session (safety: avoids colab ssh auto-creating a VM)
        r = await ac.post("/api/tunnels/start", json={"session_name": "nonexistent-session"})
        assert r.status_code == 404

        # Settings store masks secrets and never returns plaintext HF_TOKEN
        r = await ac.put(
            "/api/settings",
            json={"hf_token": "hf_secret_1234567890", "hf_endpoint": "https://hf-mirror.com"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["hf_token_configured"] is True
        assert "hf_secret_1234567890" not in json.dumps(body)
        assert body["hf_endpoint"] == "https://hf-mirror.com"

        # Delete session stops tunnel & removes from Colab
        r = await ac.delete("/api/colab/sessions/test-t4")
        assert r.status_code == 200

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_openai_proxy_errors_auth_json_and_sse_streaming(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient(
        sessions=[
            ColabSession(name="sess-a", endpoint="m-s-a", hardware="T4"),
            ColabSession(name="sess-b", endpoint="m-s-b", hardware="L4"),
        ]
    )
    tunnels = FakeTunnelManager()
    mock_http = _make_mock_upstream_client()

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
        http_client=mock_http,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # 1. No active session -> 503 OpenAI error JSON
        r = await ac.get("/v1/models")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "no_active_target"

        # 2. Active session set, but no tunnel yet -> 503
        await ac.post("/api/gateway/active", json={"session_name": "sess-a"})
        r = await ac.get("/v1/models")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "tunnel_missing"

        # 3. Connect tunnels for sess-a (18001) and sess-b (18002)
        await tunnels.start_tunnel(session_name="sess-a", local_port=18001, remote_port=8000)
        await tunnels.start_tunnel(session_name="sess-b", local_port=18002, remote_port=11434)
        store.upsert_deployment(
            DeploymentRecord(
                session_name="sess-a",
                engine="vllm",
                model_id="Qwen/Qwen2.5-7B-Instruct",
                remote_port=8000,
                local_port=18001,
            )
        )

        # 4. Proxy /v1/models (default relaxed auth accepts arbitrary key)
        r = await ac.get("/v1/models", headers={"Authorization": "Bearer colab-workbench-local"})
        assert r.status_code == 200
        assert r.headers["x-colab-target-session"] == "sess-a"
        assert r.headers["x-colab-upstream-port"] == "18001"
        assert r.json()["data"][0]["id"] == "Qwen/Qwen2.5-7B-Instruct"

        # 5. Per-session override via X-Colab-Session header
        r = await ac.get("/v1/models", headers={"X-Colab-Session": "sess-b"})
        assert r.status_code == 200
        assert r.headers["x-colab-target-session"] == "sess-b"
        assert r.json()["data"][0]["id"] == "qwen3:8b"

        # 6. Proxy /v1/chat/completions non-streaming JSON
        r = await ac.post(
            "/v1/chat/completions",
            json={"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r.status_code == 200
        assert "Reply from port 18001" in r.json()["choices"][0]["message"]["content"]

        # 7. Proxy /v1/chat/completions SSE streaming passthrough
        async with ac.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            collected = []
            async for line in resp.aiter_lines():
                if line:
                    collected.append(line)
            joined = "\n".join(collected)
            assert "Hello " in joined
            assert "Colab!" in joined
            assert "data: [DONE]" in joined

        # 8. Optional local API key enforcement
        await ac.put("/api/settings", json={"workbench_api_key": "my-local-secret"})
        r = await ac.get("/v1/models")
        assert r.status_code == 401
        r = await ac.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
        assert r.status_code == 401
        r = await ac.get("/v1/models", headers={"Authorization": "Bearer my-local-secret"})
        assert r.status_code == 200

        # 9. Gateway info includes accurate Hermes config snippets
        r = await ac.get("/api/gateway/info")
        assert r.status_code == 200
        info = r.json()
        assert info["gateway_base_url"] == "http://127.0.0.1:8787/v1"
        assert info["active_session"] == "sess-a"
        assert 'provider: "custom"' in info["snippets"]["hermes_config_yaml"]
        assert "model_aliases:" in info["snippets"]["hermes_alias_yaml"]

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_deploy_pipeline_end_to_end_mocked(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient(
        sessions=[ColabSession(name="gpu-1", endpoint="m-s-gpu1", hardware="T4")]
    )
    tunnels = FakeTunnelManager()

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
    )

    # Stub local verification call inside DeployManager so no real port is needed
    async def _fake_verify(_self, local_port: int, retries: int = 10):
        return ["Qwen/Qwen2.5-7B-Instruct"]

    monkeypatch.setattr(app.state.deployer.__class__, "_verify_local_models", _fake_verify)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.post(
            "/api/deploy",
            json={
                "mode": "existing",
                "session_name": "gpu-1",
                "config": {
                    "engine": "vllm",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "remote_port": 8000,
                    "enable_auto_tool_choice": True,
                    "tool_call_parser": "hermes",
                    "set_as_active": True,
                },
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        # Wait briefly for mocked pipeline task to finish
        for _ in range(30):
            jr = await ac.get(f"/api/deploy/{job_id}")
            snap = jr.json()
            if snap["status"] in ("succeeded", "failed"):
                break
            await asyncio.sleep(0.05)

        assert snap["status"] == "succeeded", snap
        assert all(st["status"] == "done" for st in snap["steps"])
        assert store.get_active_session() == "gpu-1"
        dep = store.get_deployment("gpu-1")
        assert dep is not None
        assert dep.model_id == "Qwen/Qwen2.5-7B-Instruct"
        assert dep.last_verified_models == ["Qwen/Qwen2.5-7B-Instruct"]


@pytest.mark.asyncio
async def test_openai_proxy_tools_fallback_non_streaming_sse_and_non_retry_400(tmp_path):
    """Verify Layer A proxy retry fallback for Ollama 'does not support tools' HTTP 400 errors."""
    captured_payloads: list[dict[str, Any]] = []
    mode_holder = {"mode": "unsupported_tools"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        mode = mode_holder["mode"]

        if mode == "other_400":
            return httpx.Response(
                400,
                json={"error": {"message": "invalid temperature: must be between 0 and 2", "type": "invalid_request_error"}},
            )

        if mode == "always_400_tools":
            return httpx.Response(
                400,
                json={"error": {"message": "model does not support tools"}},
            )

        # Simulate Ollama rejecting any payload containing tools or functions
        if "tools" in payload or "functions" in payload:
            if payload.get("stream"):
                # Even if upstream sends chunked 400 error body on stream=true, proxy must read and retry
                err_bytes = json.dumps(
                    {
                        "error": {
                            "message": "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M DOES NOT SUPPORT TOOLS",
                            "type": "api_error",
                        }
                    }
                ).encode("utf-8")

                class _ErrStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield err_bytes

                    async def aclose(self):
                        pass

                return httpx.Response(
                    400,
                    headers={"content-type": "application/json", "transfer-encoding": "chunked"},
                    stream=_ErrStream(),
                )
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M does not support tools",
                        "type": "api_error",
                    }
                },
            )

        # Retried request (without tools/functions) succeeds
        if payload.get("stream"):
            chunks = [
                b'data: {"id":"cmpl-fb-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Stream "}}]}\n\n',
                b'data: {"id":"cmpl-fb-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"fallback OK"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]

            class _OkStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    for c in chunks:
                        yield c

                async def aclose(self):
                    pass

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                stream=_OkStream(),
            )

        return httpx.Response(
            200,
            json={
                "id": "cmpl-fb-0",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Non-stream fallback OK"}}],
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient(
        sessions=[ColabSession(name="ollama-t4", endpoint="m-s-ollama", hardware="T4")]
    )
    tunnels = FakeTunnelManager()
    await tunnels.start_tunnel(session_name="ollama-t4", local_port=18005, remote_port=11434)
    store.set_active_session("ollama-t4")

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
        http_client=mock_http,
    )

    sample_tools = [
        {
            "type": "function",
            "function": {"name": "terminal", "description": "Run shell", "parameters": {"type": "object", "properties": {}}},
        }
    ]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # 1. Non-streaming fallback strips tools/tool_choice/parallel_tool_calls/functions/function_call
        captured_payloads.clear()
        mode_holder["mode"] = "unsupported_tools"
        r = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "temperature": 0.7,
                "tools": sample_tools,
                "tool_choice": "auto",
                "parallel_tool_calls": True,
                "functions": [{"name": "legacy_fn"}],
                "function_call": "auto",
            },
        )
        assert r.status_code == 200
        assert r.headers.get("x-colab-workbench-tools-fallback") == "stripped-unsupported-tools"
        assert r.json()["choices"][0]["message"]["content"] == "Non-stream fallback OK"
        assert len(captured_payloads) == 2
        assert "tools" in captured_payloads[0]
        retry_payload = captured_payloads[1]
        for stripped_key in ("tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"):
            assert stripped_key not in retry_payload
        assert retry_payload["model"] == "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M"
        assert retry_payload["messages"] == [{"role": "user", "content": "hello"}]
        assert retry_payload["temperature"] == 0.7

        # 2. SSE streaming (stream: true) fallback retries cleanly and streams chunks
        captured_payloads.clear()
        mode_holder["mode"] = "unsupported_tools"
        async with ac.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M",
                "messages": [{"role": "user", "content": "stream hi"}],
                "stream": True,
                "tools": sample_tools,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert resp.headers.get("x-colab-workbench-tools-fallback") == "stripped-unsupported-tools"
            lines = [line async for line in resp.aiter_lines() if line]
            joined = "\n".join(lines)
            assert "Stream " in joined
            assert "fallback OK" in joined
            assert "data: [DONE]" in joined
        assert len(captured_payloads) == 2
        assert captured_payloads[1]["stream"] is True
        for stripped_key in ("tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"):
            assert stripped_key not in captured_payloads[1]

        # 3. Normal HTTP 400 error NOT mentioning 'does not support tools' is NOT retried
        captured_payloads.clear()
        mode_holder["mode"] = "other_400"
        r = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "hf.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF:Q4_K_M",
                "messages": [{"role": "user", "content": "bad temp"}],
                "tools": sample_tools,
                "temperature": 99.0,
            },
        )
        assert r.status_code == 400
        assert "x-colab-workbench-tools-fallback" not in r.headers
        assert "invalid temperature" in r.json()["error"]["message"]
        assert len(captured_payloads) == 1

        # 4. Retry happens at most once even if upstream still returns 400
        captured_payloads.clear()
        mode_holder["mode"] = "always_400_tools"
        r = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "broken-model",
                "messages": [{"role": "user", "content": "hi"}],
                "functions": [{"name": "fn"}],
                "function_call": "auto",
            },
        )
        assert r.status_code == 400
        assert len(captured_payloads) == 2
        assert "functions" not in captured_payloads[1]
        assert "function_call" not in captured_payloads[1]

        # 5. HTTP 400 'does not support tools' without tools/functions in request is NOT retried
        captured_payloads.clear()
        mode_holder["mode"] = "always_400_tools"
        r = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "broken-model",
                "messages": [{"role": "user", "content": "no tools"}],
            },
        )
        assert r.status_code == 400
        assert "x-colab-workbench-tools-fallback" not in r.headers
        assert len(captured_payloads) == 1

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_openai_proxy_thinking_and_chained_fallback_encoding_and_timeouts(tmp_path, monkeypatch):
    """Regression tests for hanging/stalled proxy behavior:
    1. Accept-Encoding forced to identity (no SSE gzip buffering) & Content-Encoding stripped
    2. HTTP 400 'does not support thinking' auto-stripped (alone and chained with tools fallback)
    3. Explicit timeout returns actionable 504 JSON (never hangs 10 minutes silently)
    4. Mid-stream ReadTimeout yields clean SSE error event + [DONE] instead of crashing
    5. 'stream: true' stays unbuffered even without text/event-stream or chunked header
    """
    import gzip

    captured_requests: list[httpx.Request] = []
    captured_payloads: list[dict[str, Any]] = []
    mode_holder = {"mode": "thinking_and_tools"}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        mode = mode_holder["mode"]

        if mode == "timeout_connect_or_read":
            raise httpx.ReadTimeout("upstream stalled", request=request)

        if request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(payload)

            if mode == "stream_mid_timeout":
                class _StallingStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b'data: {"id":"cmpl-t","choices":[{"index":0,"delta":{"content":"Part1"}}]}\n\n'
                        raise httpx.ReadTimeout("next chunk timed out", request=request)

                    async def aclose(self):
                        pass

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_StallingStream(),
                )

            if mode == "stream_no_sse_header":
                class _PlainStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b'data: {"id":"cmpl-p","choices":[{"index":0,"delta":{"content":"Unbuffered"}}]}\n\n'
                        yield b"data: [DONE]\n\n"

                    async def aclose(self):
                        pass

                return httpx.Response(
                    200,
                    headers={"content-type": "text/plain"},
                    stream=_PlainStream(),
                )

            if mode == "thinking_and_tools":
                if any(k in payload for k in ("reasoning_effort", "reasoning", "think", "thinking")):
                    return httpx.Response(
                        400,
                        json={"error": {"message": '"hermes3:8b" does not support thinking', "type": "invalid_request_error"}},
                    )
                if "tools" in payload or "functions" in payload:
                    return httpx.Response(
                        400,
                        json={"error": {"message": "model does not support tools", "type": "invalid_request_error"}},
                    )
                compressed = gzip.compress(
                    json.dumps(
                        {
                            "id": "cmpl-chain",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered OK"}}],
                        }
                    ).encode("utf-8")
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json", "content-encoding": "gzip"},
                    content=compressed,
                )

        return httpx.Response(200, json={"object": "list", "data": []})

    monkeypatch.setenv("WORKBENCH_PROXY_READ_TIMEOUT", "45")
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient(sessions=[ColabSession(name="ollama-t4", endpoint="m-s-ollama", hardware="T4")])
    tunnels = FakeTunnelManager()
    await tunnels.start_tunnel(session_name="ollama-t4", local_port=18006, remote_port=11434)
    store.set_active_session("ollama-t4")

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
        http_client=mock_http,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # 1. Chained thinking -> tools fallback + Accept-Encoding: identity + Content-Encoding stripped
        mode_holder["mode"] = "thinking_and_tools"
        r = await ac.post(
            "/v1/chat/completions",
            headers={"Accept-Encoding": "gzip, deflate, br"},
            json={
                "model": "hf.co/demo/model:Q4_K_M",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "medium",
                "tools": [{"type": "function", "function": {"name": "ls"}}],
            },
        )
        assert r.status_code == 200
        assert r.headers.get("x-colab-workbench-thinking-fallback") == "stripped-unsupported-thinking"
        assert r.headers.get("x-colab-workbench-tools-fallback") == "stripped-unsupported-tools"
        assert "content-encoding" not in r.headers
        assert r.json()["choices"][0]["message"]["content"] == "Recovered OK"
        assert len(captured_payloads) == 3
        assert captured_requests[0].headers.get("accept-encoding") == "identity"
        assert captured_requests[0].extensions["timeout"]["read"] == pytest.approx(45.0)

        # 2. Metadata GET /v1/models uses fast 20s read timeout and returns actionable 504 on stall
        captured_requests.clear()
        mode_holder["mode"] = "timeout_connect_or_read"
        r = await ac.get("/v1/models")
        assert r.status_code == 504
        assert r.json()["error"]["code"] == "upstream_timeout"
        assert "ollama ps" in r.json()["error"]["message"]
        assert captured_requests[0].extensions["timeout"]["read"] == pytest.approx(20.0)

        # 3. Mid-stream ReadTimeout emits SSE error event + [DONE] cleanly
        mode_holder["mode"] = "stream_mid_timeout"
        async with ac.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "hermes3:8b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-accel-buffering") == "no"
            assert resp.headers.get("cache-control") == "no-cache"
            assert "content-encoding" not in resp.headers
            body_text = "".join([chunk async for chunk in resp.aiter_text()])
            assert "Part1" in body_text
            assert "upstream_stream_timeout" in body_text
            assert "data: [DONE]" in body_text

        # 4. stream: true stays StreamingResponse even if upstream returns text/plain without chunked header
        mode_holder["mode"] = "stream_no_sse_header"
        async with ac.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "hermes3:8b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-accel-buffering") == "no"
            text = "".join([chunk async for chunk in resp.aiter_text()])
            assert "Unbuffered" in text
            assert "data: [DONE]" in text

    await mock_http.aclose()
