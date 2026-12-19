"""FastAPI application and CLI entrypoint for Colab LLM Workbench."""

from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.catalog import (
    ACCELERATOR_CATALOG,
    MODEL_PRESETS,
    build_integration_snippets,
    normalize_gateway_base_url,
    search_huggingface_models,
)
from backend.colab_cli import (
    DEFAULT_FALLBACK_CHAINS,
    ColabCLIClient,
    ColabCLIError,
    generate_session_name,
)
from backend.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    STATIC_DIR,
    SecretsManager,
    build_network_info,
    resolve_bind_host,
    resolve_bind_port,
)
from backend.deploy_manager import DeployManager
from backend.models import (
    AdoptSessionRequest,
    DeployConfig,
    DeployRequest,
    FavoriteToggleRequest,
    ProvisionRequest,
    SettingsUpdateRequest,
    TunnelStartRequest,
)
from backend.notifier import WeComNotifier
from backend.provision_manager import ProvisionManager
from backend.proxy import create_openai_proxy_router
from backend.scripts import generate_preview_script, generate_tail_server_log_script, redact_secrets
from backend.state_store import StateStore
from backend.tunnel_manager import TunnelManager


def _resolve_request_origin(request: Request) -> str:
    """Derive the external origin (scheme://host[:port]) from an incoming HTTP request."""
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
    forwarded_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if forwarded_host:
        scheme = forwarded_proto or request.url.scheme or "http"
        return f"{scheme}://{forwarded_host}".rstrip("/")
    return str(request.base_url).rstrip("/")


def create_app(
    *,
    colab_client: Optional[ColabCLIClient] = None,
    state_store: Optional[StateStore] = None,
    secrets_manager: Optional[SecretsManager] = None,
    tunnel_manager: Optional[TunnelManager] = None,
    provision_manager: Optional[ProvisionManager] = None,
    notifier: Optional[WeComNotifier] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    bind_host: Optional[str] = None,
    bind_port: Optional[int] = None,
) -> FastAPI:
    """Create and wire the Colab LLM Workbench FastAPI app."""
    colab = colab_client or ColabCLIClient()
    state = state_store or StateStore()
    secrets = secrets_manager or SecretsManager()
    tunnels = tunnel_manager or TunnelManager(colab_bin=colab.colab_bin)

    def _get_network_info(request: Optional[Request] = None) -> Dict[str, Any]:
        effective_host = bind_host if bind_host is not None else resolve_bind_host()
        req_port = request.url.port if request is not None else None
        effective_port = (
            bind_port
            if bind_port is not None
            else (req_port or resolve_bind_port())
        )
        return build_network_info(bind_host=effective_host, port=effective_port)

    wecom_notifier = notifier or WeComNotifier(
        secrets_manager=secrets,
        state_store=state,
        network_info_getter=_get_network_info,
    )
    provisioner = provision_manager or ProvisionManager(
        colab_client=colab,
        state_store=state,
        notifier=wecom_notifier,
    )
    deployer = DeployManager(
        colab_client=colab,
        tunnel_manager=tunnels,
        state_store=state,
        secrets_manager=secrets,
        provision_manager=provisioner,
        notifier=wecom_notifier,
    )

    owns_http_client = http_client is None
    client_holder: Dict[str, Optional[httpx.AsyncClient]] = {
        "external": http_client,
        "proxy": http_client,
    }

    def _get_http_client() -> httpx.AsyncClient:
        if client_holder["external"] is None:
            client_holder["external"] = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
            )
        return client_holder["external"]

    def _get_proxy_http_client() -> httpx.AsyncClient:
        if client_holder["proxy"] is None:
            client_holder["proxy"] = httpx.AsyncClient(
                # Loopback 127.0.0.1 SSH tunnels must NEVER be routed through system HTTP_PROXY/ALL_PROXY
                trust_env=False,
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=60.0, pool=15.0),
            )
        return client_holder["proxy"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_http_client()
        _get_proxy_http_client()
        try:
            yield
        finally:
            await provisioner.cancel_all()
            await tunnels.stop_all()
            if owns_http_client:
                closed_ids = set()
                for key in ("external", "proxy"):
                    cli = client_holder[key]
                    if cli is not None and id(cli) not in closed_ids:
                        closed_ids.add(id(cli))
                        await cli.aclose()
                    client_holder[key] = None

    app = FastAPI(
        title="Colab LLM Workbench",
        version="0.1.0",
        description="Local & LAN Web Workbench for Google Colab CLI, LLM Serving (vLLM/Ollama), SSH Tunnels, and OpenAI Gateway.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose services on app.state for inspection/testing
    app.state.colab = colab
    app.state.store = state
    app.state.secrets = secrets
    app.state.tunnels = tunnels
    app.state.notifier = wecom_notifier
    app.state.provisioner = provisioner
    app.state.deployer = deployer

    # ------------------------------------------------------------------
    # Health, Network & Catalog
    # ------------------------------------------------------------------

    @app.get("/api/network")
    async def api_network(request: Request) -> Dict[str, Any]:
        return _get_network_info(request)

    @app.get("/api/health")
    async def api_health(request: Request) -> Dict[str, Any]:
        active = state.get_active_session()
        tunnel_map = tunnels.list_tunnels()
        connected_count = sum(1 for t in tunnel_map.values() if t.status == "connected")
        active_tunnel = tunnel_map.get(active) if active else None
        net_info = _get_network_info(request)
        return {
            "status": "ok",
            "version": "0.1.0",
            "colab_bin": colab.colab_bin,
            "active_session": active,
            "active_tunnel_status": active_tunnel.status if active_tunnel else None,
            "connected_tunnels": connected_count,
            **net_info,
            "network": net_info,
        }

    @app.get("/api/catalog")
    async def api_catalog(request: Request) -> Dict[str, Any]:
        return {
            "accelerators": ACCELERATOR_CATALOG,
            "presets": MODEL_PRESETS,
            "favorites": state.get_favorite_presets(),
            "default_fallback_chains": DEFAULT_FALLBACK_CHAINS,
            "network": _get_network_info(request),
        }

    @app.post("/api/catalog/favorites/toggle")
    async def api_toggle_favorite(req: FavoriteToggleRequest) -> Dict[str, Any]:
        is_favorite, favorites = state.toggle_favorite_preset(req.preset_id)
        return {
            "preset_id": req.preset_id,
            "is_favorite": is_favorite,
            "favorites": favorites,
        }

    @app.get("/api/catalog/hf-search")
    async def api_catalog_hf_search(
        q: str = "",
        uncensored_only: bool = True,
        model_format: str = Query(default="all", alias="format"),
        limit: int = Query(default=12, ge=1, le=50),
    ):
        fmt = (model_format or "all").strip().lower()
        if fmt not in ("all", "gguf", "safetensors"):
            raise HTTPException(
                status_code=400,
                detail="format 参数仅支持 all、gguf 或 safetensors。",
            )
        try:
            return await search_huggingface_models(
                _get_http_client(),
                query=q,
                uncensored_only=uncensored_only,
                format_filter=fmt,
                limit=limit,
                hf_token=secrets.get_hf_token(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except httpx.TimeoutException:
            msg = "连接 HuggingFace API 超时，请稍后重试或检查网络/代理设置。"
            return JSONResponse(
                status_code=502,
                content={
                    "query": q,
                    "uncensored_only": uncensored_only,
                    "format": fmt,
                    "count": 0,
                    "results": [],
                    "error": msg,
                    "detail": msg,
                },
            )
        except httpx.HTTPStatusError as exc:
            msg = f"HuggingFace API 返回异常状态码 HTTP {exc.response.status_code}。"
            return JSONResponse(
                status_code=502,
                content={
                    "query": q,
                    "uncensored_only": uncensored_only,
                    "format": fmt,
                    "count": 0,
                    "results": [],
                    "error": msg,
                    "detail": msg,
                },
            )
        except httpx.HTTPError as exc:
            msg = f"无法连接 HuggingFace API: {exc}"
            return JSONResponse(
                status_code=502,
                content={
                    "query": q,
                    "uncensored_only": uncensored_only,
                    "format": fmt,
                    "count": 0,
                    "results": [],
                    "error": msg,
                    "detail": msg,
                },
            )

    # ------------------------------------------------------------------
    # Colab Resource Management
    # ------------------------------------------------------------------

    @app.get("/api/colab/usage")
    async def api_colab_usage() -> Dict[str, Any]:
        try:
            usage = await colab.get_usage()
            return usage.model_dump()
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    @app.get("/api/colab/sessions")
    async def api_colab_sessions() -> Dict[str, Any]:
        try:
            live_sessions = await colab.list_sessions()
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

        deployments = state.list_deployments()
        adopted_map = state.list_adopted_sessions()
        adopted_endpoints = {
            v.get("endpoint")
            for v in adopted_map.values()
            if isinstance(v, dict) and v.get("endpoint")
        }
        tunnel_map = tunnels.list_tunnels()
        active_session = state.get_active_session()

        enriched: List[Dict[str, Any]] = []
        live_names = set()
        for sess in live_sessions:
            live_names.add(sess.name)
            dep = deployments.get(sess.name)
            tun = tunnel_map.get(sess.name)
            item = sess.model_dump()
            if sess.is_orphan:
                item["source"] = "web_orphan"
            elif sess.name in adopted_map or sess.endpoint in adopted_endpoints:
                item["source"] = "web_adopted"
            else:
                item["source"] = item.get("source") or "cli"
            item["target_id"] = sess.target_id
            item["is_active_target"] = (not sess.is_orphan and sess.name == active_session)
            item["deployment"] = dep.model_dump() if dep else None
            item["tunnel"] = tun.model_dump() if tun else None
            enriched.append(item)

        # Also list stale local deployment records whose server session has disappeared
        stale_records = [
            dep.model_dump()
            for name, dep in deployments.items()
            if name not in live_names
        ]

        return {
            "sessions": enriched,
            "active_session": active_session,
            "stale_deployments": stale_records,
        }

    @app.post("/api/colab/sessions")
    async def api_provision_session(req: ProvisionRequest) -> Dict[str, Any]:
        if not req.confirm_billing:
            raise HTTPException(
                status_code=400,
                detail="请先确认算力单元 (Compute Units) 消耗后再创建新的 Colab 运行时。",
            )
        if req.acquire_policy is not None:
            try:
                started = await provisioner.start_job(req)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            final_snap = await provisioner.wait_for_job(started.job_id)
            if final_snap.status != "succeeded":
                raise HTTPException(
                    status_code=502,
                    detail=final_snap.last_error or "Colab 运行时获取失败。",
                )
            return {
                "session_name": final_snap.acquired_session_name or final_snap.session_name,
                "colab_url": final_snap.colab_url,
                "output": "\n".join(final_snap.logs[-20:]),
                "job_id": final_snap.job_id,
                "acquired_hardware": final_snap.acquired_hardware,
                "acquired_source": final_snap.acquired_source,
                "fell_back": final_snap.fell_back,
            }

        session_name = req.session_name or generate_session_name("llm")
        try:
            res = await colab.create_session(
                session_name=session_name,
                accelerator_type=req.accelerator_type,
                accelerator=req.accelerator,
                high_mem=req.high_mem,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

        colab_url: Optional[str] = None
        try:
            colab_url = await colab.get_url(session_name)
        except Exception:
            pass

        hw_label = "CPU" if req.accelerator_type == "cpu" else (req.accelerator or "GPU")
        try:
            await wecom_notifier.notify_provision_success(
                session_name=session_name,
                hardware=hw_label,
                shape="HIGHMEM" if req.high_mem else "STANDARD",
                requested_hardware=hw_label,
                requested_high_mem=req.high_mem,
                actual_high_mem=req.high_mem,
                fell_back=False,
                acquired_source="created",
                attempt_count=1,
                round_num=1,
                colab_url=colab_url,
            )
        except Exception:
            pass

        return {
            "session_name": session_name,
            "colab_url": colab_url,
            "output": res.combined_output,
        }

    # ------------------------------------------------------------------
    # Smart Resource Acquisition / GPU Hunting Jobs (Async + SSE)
    # ------------------------------------------------------------------

    @app.post("/api/colab/provision/jobs")
    async def api_start_provision_job(req: ProvisionRequest) -> Dict[str, Any]:
        if not req.confirm_billing:
            raise HTTPException(
                status_code=400,
                detail="请先确认算力单元 (Compute Units) 消耗后再创建新的 Colab 运行时。",
            )
        try:
            snap = await provisioner.start_job(req)
            return snap.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/colab/provision/jobs")
    async def api_list_provision_jobs() -> Dict[str, Any]:
        return {"jobs": [j.model_dump() for j in provisioner.list_jobs()]}

    @app.get("/api/colab/provision/jobs/{job_id}")
    async def api_get_provision_job(job_id: str) -> Dict[str, Any]:
        snap = provisioner.get_job(job_id)
        if not snap:
            raise HTTPException(status_code=404, detail="Provision job not found")
        return snap.model_dump()

    @app.get("/api/colab/provision/jobs/{job_id}/logs")
    async def api_stream_provision_job_logs(job_id: str) -> StreamingResponse:
        if not provisioner.get_job(job_id):
            raise HTTPException(status_code=404, detail="Provision job not found")
        return StreamingResponse(
            provisioner.subscribe(job_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/colab/provision/jobs/{job_id}/cancel")
    async def api_cancel_provision_job(job_id: str) -> Dict[str, Any]:
        snap = await provisioner.cancel_job(job_id)
        if not snap:
            raise HTTPException(status_code=404, detail="Provision job not found")
        return snap.model_dump()

    @app.post("/api/colab/sessions/adopt")
    async def api_adopt_session(req: AdoptSessionRequest) -> Dict[str, Any]:
        try:
            adopted = await colab.adopt_session(req.endpoint, name=req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ColabCLIError as exc:
            if exc.error_code == "not_found":
                raise HTTPException(status_code=404, detail=str(exc))
            if exc.error_code == "name_conflict":
                raise HTTPException(status_code=409, detail=str(exc))
            if exc.error_code == "invalid_name":
                raise HTTPException(status_code=400, detail=str(exc))
            raise HTTPException(status_code=502, detail=str(exc))

        state.record_adopted_session(
            session_name=adopted["name"],
            endpoint=adopted["endpoint"],
            hardware=adopted.get("hardware", ""),
            shape=adopted.get("shape", ""),
            variant=adopted.get("variant", ""),
        )

        session_payload: Dict[str, Any] = {
            "name": adopted["name"],
            "endpoint": adopted["endpoint"],
            "hardware": adopted.get("hardware", "CPU"),
            "shape": adopted.get("shape", "STANDARD"),
            "variant": adopted.get("variant", "DEFAULT"),
            "status": None,
            "last_execution": None,
            "is_orphan": False,
            "source": "web_adopted",
            "target_id": adopted["name"],
            "already_managed": bool(adopted.get("already_managed", False)),
        }
        try:
            live_sessions = await colab.list_sessions()
            matched = next(
                (
                    s
                    for s in live_sessions
                    if not s.is_orphan and (s.endpoint == adopted["endpoint"] or s.name == adopted["name"])
                ),
                None,
            )
            if matched is not None:
                session_payload.update(matched.model_dump())
                session_payload["is_orphan"] = False
                session_payload["source"] = "web_adopted"
                session_payload["target_id"] = matched.target_id
                session_payload["already_managed"] = bool(adopted.get("already_managed", False))
        except Exception:
            pass

        return {
            "ok": True,
            "session": session_payload,
        }

    @app.post("/api/colab/sessions/stop-all")
    async def api_stop_all_sessions() -> Dict[str, Any]:
        await tunnels.stop_all()
        try:
            res = await colab.stop_session(all_sessions=True)
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        for name in list(state.list_deployments().keys()):
            state.remove_session(name)
        for name in list(state.list_adopted_sessions().keys()):
            state.remove_session(name)
        state.set_active_session(None)
        return {"stopped": "all", "output": res.combined_output}

    @app.delete("/api/colab/sessions/{session_id}")
    async def api_stop_session(session_id: str) -> Dict[str, Any]:
        await tunnels.stop_tunnel(session_id)
        try:
            res = await colab.stop_session(session=session_id)
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        state.remove_session(session_id)
        return {
            "stopped": session_id,
            "output": res.combined_output,
        }

    @app.get("/api/colab/sessions/{session_name}/url")
    async def api_session_url(session_name: str) -> Dict[str, Any]:
        try:
            url = await colab.get_url(session_name)
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        if url:
            state.update_session_metadata(session_name, colab_url=url)
        return {"session_name": session_name, "url": url}

    @app.post("/api/colab/sessions/{session_name}/gpu")
    async def api_inspect_gpu(session_name: str, force: bool = False) -> Dict[str, Any]:
        try:
            result = await colab.inspect_gpu(
                session_name,
                force=force,
                identity=secrets.get_ssh_identity(),
            )
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        state.update_session_metadata(session_name, gpu_info=result)
        return result.model_dump()

    @app.get("/api/colab/sessions/{session_name}/server-log")
    async def api_remote_server_log(session_name: str, lines: int = 80) -> Dict[str, Any]:
        try:
            res = await colab.run_remote_bash(
                session_name,
                generate_tail_server_log_script(lines=max(10, min(lines, 500))),
                identity=secrets.get_ssh_identity(),
                timeout=30.0,
            )
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        safe_out = redact_secrets(res.stdout, secrets.active_secret_values())
        return {"session_name": session_name, "log": safe_out}

    @app.delete("/api/deployments/{session_name}")
    async def api_prune_stale_deployment(session_name: str) -> Dict[str, Any]:
        await tunnels.stop_tunnel(session_name)
        state.remove_session(session_name)
        return {"removed": session_name}

    # ------------------------------------------------------------------
    # Tunnel Supervisor API
    # ------------------------------------------------------------------

    @app.get("/api/tunnels")
    async def api_list_tunnels() -> Dict[str, Any]:
        return {
            "tunnels": {k: v.model_dump() for k, v in tunnels.list_tunnels().items()},
        }

    @app.post("/api/tunnels/start")
    async def api_start_tunnel(req: TunnelStartRequest) -> Dict[str, Any]:
        # Verify the session exists on Colab first so `colab ssh --proxy-mode -s <name>`
        # NEVER accidentally auto-creates a billable VM for a typo/stale name!
        try:
            live_sessions = await colab.list_sessions()
        except ColabCLIError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

        if not any(s.name == req.session_name for s in live_sessions):
            raise HTTPException(
                status_code=404,
                detail=f"Session '{req.session_name}' is not active on Colab server. Refusing to open SSH tunnel to avoid auto-creating a new VM.",
            )

        dep = state.get_deployment(req.session_name)
        remote_port = req.remote_port or (dep.remote_port if dep else 8000)
        local_port = req.local_port or (
            dep.local_port
            if dep
            else state.allocate_local_port(exclude_ports=tunnels.active_local_ports())
        )

        info = await tunnels.start_tunnel(
            session_name=req.session_name,
            local_port=local_port,
            remote_port=remote_port,
            force=req.force,
            identity=secrets.get_ssh_identity(),
        )
        if dep:
            state.update_session_metadata(req.session_name, local_port=local_port, remote_port=remote_port)
        return info.model_dump()

    @app.post("/api/tunnels/{session_name}/stop")
    async def api_stop_tunnel(session_name: str) -> Dict[str, Any]:
        info = await tunnels.stop_tunnel(session_name)
        if info is None:
            return {"session_name": session_name, "status": "stopped"}
        return info.model_dump()

    @app.get("/api/tunnels/{session_name}/health")
    async def api_tunnel_health(
        session_name: str,
        timeout: float = Query(default=5.0, ge=1.0, le=30.0),
    ) -> Dict[str, Any]:
        if hasattr(tunnels, "probe_tunnel_health"):
            return await tunnels.probe_tunnel_health(
                session_name,
                timeout=timeout,
                http_client=_get_proxy_http_client(),
            )
        tun = tunnels.get_tunnel(session_name)
        return {
            "session_name": session_name,
            "healthy": bool(tun and tun.status == "connected"),
            "status": tun.status if tun else "missing",
        }

    # ------------------------------------------------------------------
    # Active Gateway Target & Hermes Integration Info
    # ------------------------------------------------------------------

    @app.post("/api/gateway/active")
    async def api_set_active_target(payload: Dict[str, Optional[str]]) -> Dict[str, Any]:
        session_name = payload.get("session_name")
        if session_name is not None:
            session_name = session_name.strip() or None
        active = state.set_active_session(session_name)
        return {"active_session": active}

    def _build_integrations_payload(
        request: Request,
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        if base_url is not None and base_url.strip():
            gateway_base_url = normalize_gateway_base_url(base_url.strip())
            base_origin = gateway_base_url[:-3] if gateway_base_url.endswith("/v1") else gateway_base_url
        else:
            base_origin = _resolve_request_origin(request)
            gateway_base_url = normalize_gateway_base_url(base_origin)

        active_session = state.get_active_session()
        dep = state.get_deployment(active_session) if active_session else None
        tun = tunnels.get_tunnel(active_session) if active_session else None

        active_model = "Qwen/Qwen2.5-7B-Instruct"
        if dep:
            if dep.last_verified_models:
                active_model = dep.last_verified_models[0]
            elif dep.served_model_name:
                active_model = dep.served_model_name
            else:
                active_model = dep.model_id

        direct_endpoints = []
        for name, t in tunnels.list_tunnels().items():
            d = state.get_deployment(name)
            direct_endpoints.append(
                {
                    "session_name": name,
                    "status": t.status,
                    "base_url": f"http://127.0.0.1:{t.local_port}/v1",
                    "local_port": t.local_port,
                    "remote_port": t.remote_port,
                    "model_id": (d.last_verified_models[0] if d and d.last_verified_models else (d.model_id if d else None)),
                    "engine": d.engine if d else None,
                    "is_active": name == active_session,
                }
            )

        snippets = build_integration_snippets(
            base_url=gateway_base_url,
            model_id=active_model,
            engine=dep.engine if dep else None,
            api_key_required=bool(secrets.get_workbench_api_key()),
        )

        return {
            "base_origin": base_origin,
            "gateway_base_url": gateway_base_url,
            "active_session": active_session,
            "active_model": active_model,
            "active_engine": dep.engine if dep else None,
            "active_tunnel_status": tun.status if tun else None,
            "api_key_required": bool(secrets.get_workbench_api_key()),
            "direct_endpoints": direct_endpoints,
            "network": _get_network_info(request),
            "snippets": snippets,
        }

    @app.get("/api/gateway/info")
    async def api_gateway_info(
        request: Request,
        base_url: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        return _build_integrations_payload(request, base_url=base_url)

    @app.get("/api/integrations")
    async def api_integrations(
        request: Request,
        base_url: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        return _build_integrations_payload(request, base_url=base_url)

    # ------------------------------------------------------------------
    # Deploy Pipeline & SSE Log Streaming
    # ------------------------------------------------------------------

    @app.post("/api/deploy/preview")
    async def api_deploy_preview(config: DeployConfig) -> Dict[str, Any]:
        script = generate_preview_script(
            config,
            has_hf_token=bool(secrets.get_hf_token()),
            hf_endpoint=secrets.get_hf_endpoint(),
        )
        return {"script": script}

    @app.post("/api/deploy")
    async def api_start_deploy(req: DeployRequest) -> Dict[str, Any]:
        try:
            snap = await deployer.start_deploy(req)
            return snap.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/deploy/jobs")
    async def api_list_deploy_jobs() -> Dict[str, Any]:
        return {"jobs": [j.model_dump() for j in deployer.list_jobs()]}

    @app.get("/api/deploy/{job_id}")
    async def api_get_deploy_job(job_id: str) -> Dict[str, Any]:
        snap = deployer.get_job(job_id)
        if not snap:
            raise HTTPException(status_code=404, detail="Deploy job not found")
        return snap.model_dump()

    @app.get("/api/deploy/{job_id}/stream")
    async def api_stream_deploy_job(job_id: str) -> StreamingResponse:
        if not deployer.get_job(job_id):
            raise HTTPException(status_code=404, detail="Deploy job not found")
        return StreamingResponse(
            deployer.subscribe(job_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/deploy/{job_id}/cancel")
    async def api_cancel_deploy_job(job_id: str) -> Dict[str, Any]:
        snap = await deployer.cancel_job(job_id)
        if not snap:
            raise HTTPException(status_code=404, detail="Deploy job not found")
        return snap.model_dump()

    # ------------------------------------------------------------------
    # Settings, Notifications & Local Secrets (.env)
    # ------------------------------------------------------------------

    def _build_settings_response() -> Dict[str, Any]:
        return {
            **secrets.public_summary(),
            **state.get_notification_settings().model_dump(),
        }

    @app.get("/api/settings")
    async def api_get_settings() -> Dict[str, Any]:
        return _build_settings_response()

    @app.put("/api/settings")
    @app.post("/api/settings")
    async def api_update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
        secrets.update(
            hf_token=req.hf_token,
            clear_hf_token=req.clear_hf_token,
            hf_endpoint=req.hf_endpoint,
            workbench_api_key=req.workbench_api_key,
            clear_workbench_api_key=req.clear_workbench_api_key,
            ssh_identity=req.ssh_identity,
            wecom_webhook_url=req.wecom_webhook_url,
            clear_wecom_webhook_url=req.clear_wecom_webhook_url,
        )
        state.update_notification_settings(
            notify_on_provision_success=req.notify_on_provision_success,
            notify_on_deploy_complete=req.notify_on_deploy_complete,
            notify_on_provision_failed=req.notify_on_provision_failed,
        )
        return _build_settings_response()

    @app.post("/api/notifications/test")
    async def api_test_wecom_notification() -> Dict[str, Any]:
        result = await wecom_notifier.send_test()
        ok = bool(result.get("ok"))
        via = str(result.get("via") or "skipped")
        if ok:
            via_zh = "直连" if via == "direct" else "代理回退"
            msg = f"企业微信测试提醒发送成功（{via_zh}）"
        else:
            msg = str(result.get("error") or "企业微信测试提醒发送失败")
        return {
            "ok": ok,
            "via": via,
            "message": msg,
            "error": result.get("error"),
        }

    # ------------------------------------------------------------------
    # Unified OpenAI-Compatible Reverse Proxy (/v1/*)
    # ------------------------------------------------------------------
    app.include_router(
        create_openai_proxy_router(
            state_store=state,
            tunnel_manager=tunnels,
            secrets_manager=secrets,
            http_client_getter=_get_proxy_http_client,
        )
    )

    # ------------------------------------------------------------------
    # Frontend Static Assets & Entrypoint
    # ------------------------------------------------------------------
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"message": "Colab LLM Workbench API is running. Static UI not built yet."})
        return FileResponse(str(index_file))

    return app


app = create_app()


def format_startup_banner(bind_host: str, port: int) -> str:
    """Format clear startup URLs (Local, LAN, Tailscale/VPN, and Unified /v1 API)."""
    net = build_network_info(bind_host=bind_host, port=port)
    lines: List[str] = ["", "  Colab LLM Workbench", f"  Bind Host:   {bind_host}:{port}"]

    if bind_host in ("0.0.0.0", "::", "127.0.0.1", "localhost"):
        lines.append(f"  Local UI:    {net['local_url']}")
        lines.append(f"  Local API:   {net['local_url']}/v1")
    else:
        custom_url = f"http://{bind_host}:{port}"
        lines.append(f"  Web UI:      {custom_url}")
        lines.append(f"  OpenAI API:  {custom_url}/v1")

    if net["lan_enabled"]:
        if net["lan_urls"]:
            for lan_url in net["lan_urls"]:
                lines.append(f"  LAN UI:      {lan_url}")
                lines.append(f"  LAN API:     {lan_url}/v1")
        else:
            lines.append("  LAN UI:      (no private LAN IPv4 detected; bound to 0.0.0.0)")
        for vpn_url in net["vpn_urls"]:
            lines.append(f"  VPN UI:      {vpn_url}")
            lines.append(f"  VPN API:     {vpn_url}/v1")
    else:
        lines.append(f"  LAN Access:  disabled (bound to {bind_host}; use --host 0.0.0.0 to enable)")

    lines.append("")
    return "\n".join(lines)


def cli() -> None:
    default_host = resolve_bind_host()
    default_port = resolve_bind_port()

    parser = argparse.ArgumentParser(description="Start the Colab LLM Workbench local/LAN server.")
    parser.add_argument(
        "--host",
        default=default_host,
        help=f"Bind host (default: {DEFAULT_HOST}; overridable via HOST env var)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"Bind port (default: {DEFAULT_PORT}; overridable via PORT env var)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    os.environ["HOST"] = args.host
    os.environ["PORT"] = str(args.port)
    os.environ["COLAB_WORKBENCH_HOST"] = args.host
    os.environ["COLAB_WORKBENCH_PORT"] = str(args.port)

    print(format_startup_banner(args.host, args.port), flush=True)

    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


main = cli


if __name__ == "__main__":
    main()
