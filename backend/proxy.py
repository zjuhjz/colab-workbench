"""Unified OpenAI-compatible reverse proxy (/v1/*) forwarding to the active Colab tunnel."""

from __future__ import annotations

import hmac
import json
import logging
import os
from typing import Any, AsyncIterator, Dict, Optional, Tuple

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from backend.config import SecretsManager
from backend.state_store import StateStore
from backend.tunnel_manager import TunnelManager

logger = logging.getLogger(__name__)

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
}

REQUEST_SKIP_HEADERS = HOP_BY_HOP_HEADERS | {
    "x-colab-session",
    "accept-encoding",
}

DEFAULT_PROXY_CONNECT_TIMEOUT = 10.0
DEFAULT_PROXY_METADATA_READ_TIMEOUT = 20.0
DEFAULT_PROXY_INFERENCE_READ_TIMEOUT = 120.0
DEFAULT_PROXY_WRITE_TIMEOUT = 60.0
DEFAULT_PROXY_POOL_TIMEOUT = 15.0

TOOLS_FALLBACK_STRIP_KEYS = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
)
TOOLS_FALLBACK_HEADER = "X-Colab-Workbench-Tools-Fallback"
TOOLS_FALLBACK_VALUE = "stripped-unsupported-tools"

THINKING_FALLBACK_STRIP_KEYS = (
    "reasoning_effort",
    "reasoning",
    "think",
    "thinking",
)
THINKING_FALLBACK_HEADER = "X-Colab-Workbench-Thinking-Fallback"
THINKING_FALLBACK_VALUE = "stripped-unsupported-thinking"


def _get_inference_read_timeout() -> float:
    raw = (os.environ.get("WORKBENCH_PROXY_READ_TIMEOUT") or "").strip()
    if raw:
        try:
            val = float(raw)
            return max(5.0, min(val, 600.0))
        except ValueError:
            pass
    return DEFAULT_PROXY_INFERENCE_READ_TIMEOUT


def _resolve_proxy_timeout(method: str, subpath: str) -> httpx.Timeout:
    """Return an explicit timeout that fails fast on dead/half-open tunnels."""
    is_lightweight = method.upper() in ("GET", "HEAD") or subpath.strip("/") == "models"
    read_timeout = (
        DEFAULT_PROXY_METADATA_READ_TIMEOUT
        if is_lightweight
        else _get_inference_read_timeout()
    )
    return httpx.Timeout(
        connect=DEFAULT_PROXY_CONNECT_TIMEOUT,
        read=read_timeout,
        write=DEFAULT_PROXY_WRITE_TIMEOUT,
        pool=DEFAULT_PROXY_POOL_TIMEOUT,
    )


def _parse_json_request_payload(method: str, subpath: str, body: bytes) -> Optional[Dict[str, Any]]:
    """Return parsed JSON dict for POST /v1/chat/completions or /v1/completions."""
    if method.upper() != "POST" or not body:
        return None
    normalized = subpath.strip("/")
    if normalized not in ("chat/completions", "completions"):
        return None
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_chat_payload_with_tools(method: str, subpath: str, body: bytes) -> Optional[Dict[str, Any]]:
    """Return parsed JSON dict when POST /v1/chat/completions includes tools/functions."""
    if subpath.strip("/") != "chat/completions":
        return None
    parsed = _parse_json_request_payload(method, subpath, body)
    if parsed is not None and ("tools" in parsed or "functions" in parsed):
        return parsed
    return None


def _strip_keys_from_payload(payload: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: v for k, v in payload.items() if k not in keys}


def _strip_tools_from_payload(payload: Dict[str, Any]) -> bytes:
    """Return a JSON-encoded copy of payload with all tool/function-calling keys removed."""
    return json.dumps(_strip_keys_from_payload(payload, TOOLS_FALLBACK_STRIP_KEYS)).encode("utf-8")


def _strip_thinking_from_payload(payload: Dict[str, Any]) -> bytes:
    """Return a JSON-encoded copy of payload with all thinking/reasoning keys removed."""
    return json.dumps(_strip_keys_from_payload(payload, THINKING_FALLBACK_STRIP_KEYS)).encode("utf-8")


def _is_unsupported_tools_error(status_code: int, error_body: bytes) -> bool:
    """Return True when upstream returned HTTP 400 stating the model does not support tools."""
    if status_code != 400 or not error_body:
        return False
    return "does not support tools" in error_body.decode("utf-8", errors="ignore").lower()


def _is_unsupported_thinking_error(status_code: int, error_body: bytes) -> bool:
    """Return True when upstream returned HTTP 400 stating the model does not support thinking."""
    if status_code != 400 or not error_body:
        return False
    return "does not support thinking" in error_body.decode("utf-8", errors="ignore").lower()


def _openai_error(status_code: int, message: str, err_type: str = "workbench_error", code: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code or str(status_code),
            }
        },
    )


def _check_api_key(request: Request, secrets: SecretsManager) -> Optional[JSONResponse]:
    """Validate Authorization header ONLY when WORKBENCH_API_KEY is configured."""
    expected = secrets.get_workbench_api_key()
    if not expected:
        return None

    auth_header = request.headers.get("authorization", "")
    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    elif request.headers.get("x-api-key"):
        token = request.headers.get("x-api-key", "").strip()

    if not token or not hmac.compare_digest(token, expected):
        return _openai_error(
            401,
            "Invalid or missing API key for Colab LLM Workbench gateway.",
            err_type="authentication_error",
            code="invalid_api_key",
        )
    return None


def resolve_upstream_target(
    request: Request,
    state_store: StateStore,
    tunnel_manager: TunnelManager,
) -> Tuple[Optional[str], Optional[int], Optional[JSONResponse]]:
    """Determine (session_name, local_port) for an incoming /v1/* request."""
    override_session = request.headers.get("x-colab-session")
    target_session = override_session.strip() if override_session else state_store.get_active_session()

    if not target_session:
        ui_origin = str(request.base_url).rstrip("/")
        return (
            None,
            None,
            _openai_error(
                503,
                f"No active Colab target session is configured. Open the Workbench UI ({ui_origin}), deploy a model, and set it as the Active Unified API Target.",
                err_type="service_unavailable",
                code="no_active_target",
            ),
        )

    tunnel = tunnel_manager.get_tunnel(target_session)
    if tunnel and tunnel.status == "connected":
        return target_session, tunnel.local_port, None

    # Allow forwarding if a deployment record exists and its tunnel is starting or user runs a manual tunnel on that port?
    # Wait: if tunnel is managed and not connected, report clear 503 with reconnect instructions.
    if tunnel and tunnel.status != "connected":
        detail = f" ({tunnel.last_error})" if tunnel.last_error else ""
        return (
            target_session,
            None,
            _openai_error(
                503,
                f"SSH tunnel for session '{target_session}' is currently '{tunnel.status}'{detail}. Reconnect the tunnel in the Workbench UI.",
                err_type="service_unavailable",
                code="tunnel_not_connected",
            ),
        )

    return (
        target_session,
        None,
        _openai_error(
            503,
            f"No active SSH tunnel found for session '{target_session}'. Start the tunnel in the Workbench UI.",
            err_type="service_unavailable",
            code="tunnel_missing",
        ),
    )


def create_openai_proxy_router(
    *,
    state_store: StateStore,
    tunnel_manager: TunnelManager,
    secrets_manager: SecretsManager,
    http_client_getter,
) -> APIRouter:
    """Create the /v1/* OpenAI-compatible reverse proxy router."""
    router = APIRouter()

    async def _forward(request: Request, subpath: str) -> Response:
        auth_err = _check_api_key(request, secrets_manager)
        if auth_err is not None:
            return auth_err

        session_name, local_port, target_err = resolve_upstream_target(
            request, state_store, tunnel_manager
        )
        if target_err is not None or local_port is None:
            return target_err  # type: ignore[return-value]

        upstream_url = f"http://127.0.0.1:{local_port}/v1/{subpath.lstrip('/')}"
        if request.url.query:
            upstream_url = f"{upstream_url}?{request.url.query}"

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in REQUEST_SKIP_HEADERS
        }
        # Prevent upstream gzip compression from buffering SSE streaming chunks
        fwd_headers["Accept-Encoding"] = "identity"

        body = await request.body()
        parsed_payload = _parse_json_request_payload(request.method, subpath, body)
        requested_stream = bool(parsed_payload.get("stream")) if parsed_payload else False
        is_chat_completions = request.method.upper() == "POST" and subpath.strip("/") == "chat/completions"
        req_timeout = _resolve_proxy_timeout(request.method, subpath)

        client: httpx.AsyncClient = http_client_getter()

        async def _send_upstream(
            req_headers: Dict[str, str],
            req_content: Optional[bytes],
        ) -> Tuple[Optional[httpx.Response], Optional[JSONResponse]]:
            req = client.build_request(
                method=request.method,
                url=upstream_url,
                headers=req_headers,
                content=req_content,
                timeout=req_timeout,
            )
            try:
                return await client.send(req, stream=True), None
            except httpx.ConnectError as exc:
                return None, _openai_error(
                    502,
                    f"Unable to connect to Colab tunnel for '{session_name}' at 127.0.0.1:{local_port}: {exc}. "
                    f"Check that the remote model server is running and reconnect the SSH tunnel in Workbench UI.",
                    err_type="bad_gateway",
                    code="upstream_connect_error",
                )
            except httpx.TimeoutException as exc:
                return None, _openai_error(
                    504,
                    f"Upstream model server for '{session_name}' (127.0.0.1:{local_port}) timed out after {req_timeout.read:.0f}s: {exc}. "
                    f"Common causes: half-open/stalled Colab SSH tunnel, reclaimed Colab runtime, model cold-loading, "
                    f"or Ollama offloading layers to slow CPU (check remote logs / `ollama ps`).",
                    err_type="gateway_timeout",
                    code="upstream_timeout",
                )
            except httpx.HTTPError as exc:
                return None, _openai_error(
                    502,
                    f"Proxy error communicating with '{session_name}': {exc}",
                    err_type="bad_gateway",
                    code="upstream_http_error",
                )

        def _build_resp_headers(
            upstream: httpx.Response,
            *,
            tools_fallback: bool = False,
            thinking_fallback: bool = False,
        ) -> Dict[str, str]:
            headers = {
                k: v
                for k, v in upstream.headers.items()
                if k.lower() not in HOP_BY_HOP_HEADERS
            }
            if session_name:
                headers["X-Colab-Target-Session"] = session_name
            headers["X-Colab-Upstream-Port"] = str(local_port)
            if tools_fallback:
                headers[TOOLS_FALLBACK_HEADER] = TOOLS_FALLBACK_VALUE
            if thinking_fallback:
                headers[THINKING_FALLBACK_HEADER] = THINKING_FALLBACK_VALUE
            return headers

        upstream_resp, send_err = await _send_upstream(fwd_headers, body if body else None)
        if send_err is not None or upstream_resp is None:
            return send_err  # type: ignore[return-value]

        tools_fallback_applied = False
        thinking_fallback_applied = False
        active_payload = dict(parsed_payload) if (is_chat_completions and parsed_payload is not None) else None

        # Smart fallback for Ollama compatibility:
        # 1) Strip unsupported thinking/reasoning keys on HTTP 400 "... does not support thinking"
        # 2) Strip unsupported tools/functions keys on HTTP 400 "... does not support tools"
        # Each fallback triggers at most once, leaving HTTP 200 streaming responses completely unbuffered.
        while upstream_resp.status_code == 400 and active_payload is not None:
            has_tools = "tools" in active_payload or "functions" in active_payload
            has_thinking = any(k in active_payload for k in THINKING_FALLBACK_STRIP_KEYS)
            can_retry_tools = has_tools and not tools_fallback_applied
            can_retry_thinking = has_thinking and not thinking_fallback_applied
            if not (can_retry_tools or can_retry_thinking):
                break

            try:
                err_content = await upstream_resp.aread()
            except httpx.TimeoutException as exc:
                return _openai_error(
                    504,
                    f"Upstream error response from '{session_name}' timed out: {exc}",
                    err_type="gateway_timeout",
                    code="upstream_timeout",
                )
            except httpx.HTTPError as exc:
                return _openai_error(
                    502,
                    f"Proxy error reading upstream response from '{session_name}': {exc}",
                    err_type="bad_gateway",
                    code="upstream_http_error",
                )
            finally:
                await upstream_resp.aclose()

            if can_retry_thinking and _is_unsupported_thinking_error(upstream_resp.status_code, err_content):
                logger.info(
                    "Upstream '%s' returned HTTP 400 (does not support thinking); retrying once without thinking fields.",
                    session_name,
                )
                active_payload = _strip_keys_from_payload(active_payload, THINKING_FALLBACK_STRIP_KEYS)
                retry_body = json.dumps(active_payload).encode("utf-8")
                retry_headers = dict(fwd_headers)
                if not any(k.lower() == "content-type" for k in retry_headers):
                    retry_headers["content-type"] = "application/json"

                upstream_resp, retry_err = await _send_upstream(retry_headers, retry_body)
                if retry_err is not None or upstream_resp is None:
                    return retry_err  # type: ignore[return-value]
                thinking_fallback_applied = True
                continue

            if can_retry_tools and _is_unsupported_tools_error(upstream_resp.status_code, err_content):
                logger.info(
                    "Upstream '%s' returned HTTP 400 (does not support tools); retrying once without tool fields.",
                    session_name,
                )
                active_payload = _strip_keys_from_payload(active_payload, TOOLS_FALLBACK_STRIP_KEYS)
                retry_body = json.dumps(active_payload).encode("utf-8")
                retry_headers = dict(fwd_headers)
                if not any(k.lower() == "content-type" for k in retry_headers):
                    retry_headers["content-type"] = "application/json"

                upstream_resp, retry_err = await _send_upstream(retry_headers, retry_body)
                if retry_err is not None or upstream_resp is None:
                    return retry_err  # type: ignore[return-value]
                tools_fallback_applied = True
                continue

            return Response(
                content=err_content,
                status_code=upstream_resp.status_code,
                headers=_build_resp_headers(
                    upstream_resp,
                    tools_fallback=tools_fallback_applied,
                    thinking_fallback=thinking_fallback_applied,
                ),
                media_type=upstream_resp.headers.get("content-type") or None,
            )

        resp_headers = _build_resp_headers(
            upstream_resp,
            tools_fallback=tools_fallback_applied,
            thinking_fallback=thinking_fallback_applied,
        )

        content_type = upstream_resp.headers.get("content-type", "")
        ct_lower = content_type.lower()
        is_stream = (
            "text/event-stream" in ct_lower
            or (
                upstream_resp.status_code == 200
                and upstream_resp.headers.get("transfer-encoding", "").lower() == "chunked"
                and request.method.upper() == "POST"
            )
            or (
                requested_stream
                and upstream_resp.status_code == 200
                and "application/json" not in ct_lower
            )
        )

        if is_stream:
            async def _stream_body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        if chunk:
                            yield chunk
                except httpx.TimeoutException as exc:
                    logger.warning(
                        "Upstream stream timed out for '%s' (127.0.0.1:%s): %s",
                        session_name,
                        local_port,
                        exc,
                    )
                    err_payload = {
                        "error": {
                            "message": (
                                f"Upstream model stream for '{session_name}' timed out waiting for tokens "
                                f"({req_timeout.read:.0f}s). Check SSH tunnel liveness, Colab runtime status, "
                                f"or whether Ollama offloaded layers to slow CPU (`ollama ps`)."
                            ),
                            "type": "gateway_timeout",
                            "code": "upstream_stream_timeout",
                        }
                    }
                    yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                except httpx.HTTPError as exc:
                    logger.warning(
                        "Upstream stream interrupted for '%s' (127.0.0.1:%s): %s",
                        session_name,
                        local_port,
                        exc,
                    )
                    err_payload = {
                        "error": {
                            "message": (
                                f"Upstream model stream for '{session_name}' was interrupted: {exc}. "
                                f"Check SSH tunnel and Colab runtime status."
                            ),
                            "type": "bad_gateway",
                            "code": "upstream_stream_error",
                        }
                    }
                    yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                finally:
                    await upstream_resp.aclose()

            resp_headers.setdefault("Cache-Control", "no-cache")
            resp_headers.setdefault("X-Accel-Buffering", "no")
            return StreamingResponse(
                _stream_body(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=content_type or "text/event-stream",
            )

        try:
            content = await upstream_resp.aread()
        except httpx.TimeoutException as exc:
            return _openai_error(
                504,
                f"Upstream response body from '{session_name}' timed out after {req_timeout.read:.0f}s: {exc}. "
                f"Reconnect the SSH tunnel or check remote server logs / `ollama ps`.",
                err_type="gateway_timeout",
                code="upstream_timeout",
            )
        except httpx.HTTPError as exc:
            return _openai_error(
                502,
                f"Proxy error reading response from '{session_name}': {exc}",
                err_type="bad_gateway",
                code="upstream_http_error",
            )
        finally:
            await upstream_resp.aclose()

        return Response(
            content=content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )

    @router.get("/v1/models")
    async def list_models(request: Request) -> Response:
        return await _forward(request, "models")

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _forward(request, "chat/completions")

    @router.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _forward(request, "completions")

    @router.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        return await _forward(request, "embeddings")

    @router.api_route("/v1/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def proxy_catchall(request: Request, subpath: str) -> Response:
        return await _forward(request, subpath)

    return router
