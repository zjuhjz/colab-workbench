"""Local SSH Tunnel Supervisor using OpenSSH + official `colab ssh --proxy-mode`."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from backend.config import resolve_colab_bin, resolve_ssh_bin
from backend.models import TunnelInfo, TunnelState, utc_now_iso

MAX_LOG_LINES = 200


def build_ssh_tunnel_cmd(
    *,
    session_name: str,
    local_port: int,
    remote_port: int,
    force: bool = False,
    identity: Optional[str] = None,
    colab_bin: Optional[str] = None,
    ssh_bin: Optional[str] = None,
) -> List[str]:
    """Construct the OpenSSH `-L` port-forward command bridged via `colab ssh --proxy-mode`."""
    if not session_name or not session_name.strip():
        raise ValueError("session_name is required")
    if not (1 <= local_port <= 65535) or not (1 <= remote_port <= 65535):
        raise ValueError("Ports must be between 1 and 65535")

    colab_exe = colab_bin or resolve_colab_bin()
    ssh_exe = ssh_bin or resolve_ssh_bin()

    proxy_argv: List[str] = [colab_exe, "ssh", "--proxy-mode", "-s", session_name.strip()]
    if force:
        proxy_argv.append("--force")
    if identity:
        proxy_argv.extend(["--identity", identity])
    proxy_cmd = shlex.join(proxy_argv)

    cmd: List[str] = [
        ssh_exe,
        "-N",
        "-T",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-o",
        "TCPKeepAlive=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
    ]
    if identity:
        ssh_identity = os.path.expanduser(identity)
        if ssh_identity.endswith(".pub"):
            priv = ssh_identity.removesuffix(".pub")
            if os.path.exists(priv):
                ssh_identity = priv
        cmd.extend(["-i", ssh_identity])

    cmd.append("root@colab-runtime")
    return cmd


def _can_connect_tcp(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass
class _ManagedTunnel:
    session_name: str
    local_port: int
    remote_port: int
    force: bool
    process: Optional[asyncio.subprocess.Process] = None
    status: TunnelState = "stopped"
    started_at: Optional[str] = None
    last_error: Optional[str] = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_LOG_LINES))
    watcher_task: Optional[asyncio.Task[None]] = None
    stderr_task: Optional[asyncio.Task[None]] = None

    def to_info(self) -> TunnelInfo:
        pid = self.process.pid if self.process and self.process.returncode is None else None
        return TunnelInfo(
            session_name=self.session_name,
            local_port=self.local_port,
            remote_port=self.remote_port,
            status=self.status,
            pid=pid,
            force=self.force,
            started_at=self.started_at,
            last_error=self.last_error,
            logs=list(self.logs),
        )


class TunnelManager:
    """Supervises background SSH port-forwarding tunnels to Colab sessions."""

    def __init__(
        self,
        *,
        colab_bin: Optional[str] = None,
        ssh_bin: Optional[str] = None,
    ) -> None:
        self.colab_bin = colab_bin or resolve_colab_bin()
        self.ssh_bin = ssh_bin or resolve_ssh_bin()
        self._tunnels: Dict[str, _ManagedTunnel] = {}
        self._lock = asyncio.Lock()

    def list_tunnels(self) -> Dict[str, TunnelInfo]:
        return {name: t.to_info() for name, t in self._tunnels.items()}

    def get_tunnel(self, session_name: str) -> Optional[TunnelInfo]:
        t = self._tunnels.get(session_name)
        return t.to_info() if t else None

    def active_local_ports(self) -> set[int]:
        return {
            t.local_port
            for t in self._tunnels.values()
            if t.status in ("starting", "connected")
        }

    async def start_tunnel(
        self,
        *,
        session_name: str,
        local_port: int,
        remote_port: int,
        force: bool = False,
        identity: Optional[str] = None,
        startup_wait_seconds: float = 12.0,
    ) -> TunnelInfo:
        """Start (or restart) an SSH tunnel for `session_name` and wait until local forward port listens."""
        async with self._lock:
            await self._stop_unlocked(session_name)

            argv = build_ssh_tunnel_cmd(
                session_name=session_name,
                local_port=local_port,
                remote_port=remote_port,
                force=force,
                identity=identity,
                colab_bin=self.colab_bin,
                ssh_bin=self.ssh_bin,
            )

            entry = _ManagedTunnel(
                session_name=session_name,
                local_port=local_port,
                remote_port=remote_port,
                force=force,
                status="starting",
                started_at=utc_now_iso(),
            )
            entry.logs.append(f"[tunnel] Starting SSH tunnel 127.0.0.1:{local_port} -> remote 127.0.0.1:{remote_port} (force={force})")

            env = os.environ.copy()
            env.setdefault("NO_COLOR", "1")

            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                env=env,
            )
            entry.process = proc
            self._tunnels[session_name] = entry

            entry.stderr_task = asyncio.create_task(self._drain_stream(entry, proc.stderr))
            entry.watcher_task = asyncio.create_task(self._watch_process(entry, proc))

        # Wait briefly outside lock for local port to open or process to fail early
        deadline = asyncio.get_running_loop().time() + startup_wait_seconds
        while asyncio.get_running_loop().time() < deadline:
            if proc.returncode is not None:
                break
            if await asyncio.to_thread(_can_connect_tcp, local_port):
                entry.status = "connected"
                entry.logs.append(f"[tunnel] Port 127.0.0.1:{local_port} is listening and ready.")
                return entry.to_info()
            await asyncio.sleep(0.3)

        if proc.returncode is not None:
            # Allow stderr drain to finish flushing error message
            await asyncio.sleep(0.1)
            if not entry.last_error:
                entry.last_error = f"SSH tunnel exited immediately with code {proc.returncode}"
            entry.status = "error"
            return entry.to_info()

        # Process is still alive even if port check hasn't flipped yet (slow WS handshake)
        if entry.status == "starting":
            entry.status = "connected"
            entry.logs.append(f"[tunnel] SSH process alive (PID={proc.pid}); forwarding active.")
        return entry.to_info()

    async def _drain_stream(
        self,
        entry: _ManagedTunnel,
        stream: Optional[asyncio.StreamReader],
    ) -> None:
        if stream is None:
            return
        while True:
            raw = await stream.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            entry.logs.append(line)
            if "429" in line:
                entry.last_error = "Colab SSH slot limit reached (HTTP 429). Try Reconnect with --force."
            elif (
                "Permission denied" in line
                or "Address already in use" in line
                or "open failed" in line
                or "Connection refused" in line
                or "Broken pipe" in line
                or "Connection closed" in line
                or "Error" in line
            ):
                entry.last_error = line

    async def probe_tunnel_health(
        self,
        session_name: str,
        *,
        timeout: float = 5.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Dict[str, Any]:
        """Actively probe whether a tunnel's remote /v1/models responds (detects half-open/zombie tunnels)."""
        entry = self._tunnels.get(session_name)
        if entry is None:
            return {
                "session_name": session_name,
                "healthy": False,
                "status": "missing",
                "reason": "no_tunnel",
                "detail": f"No active SSH tunnel found for session '{session_name}'.",
            }

        proc_alive = bool(entry.process and entry.process.returncode is None)
        if entry.status != "connected" or not proc_alive:
            if entry.status == "connected" and not proc_alive:
                entry.status = "error"
                entry.last_error = entry.last_error or "SSH tunnel process is no longer running."
            return {
                "session_name": session_name,
                "local_port": entry.local_port,
                "remote_port": entry.remote_port,
                "healthy": False,
                "status": entry.status,
                "reason": "process_dead" if not proc_alive else "not_connected",
                "detail": entry.last_error or f"SSH tunnel is '{entry.status}'.",
            }

        tcp_ok = await asyncio.to_thread(_can_connect_tcp, entry.local_port, "127.0.0.1", 0.5)
        if not tcp_ok:
            msg = f"Local tunnel port 127.0.0.1:{entry.local_port} is not accepting connections."
            entry.last_error = msg
            return {
                "session_name": session_name,
                "local_port": entry.local_port,
                "remote_port": entry.remote_port,
                "healthy": False,
                "status": entry.status,
                "reason": "port_unreachable",
                "detail": msg,
            }

        url = f"http://127.0.0.1:{entry.local_port}/v1/models"
        started = time.monotonic()
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(connect=min(timeout, 3.0), read=timeout, write=min(timeout, 3.0), pool=3.0),
        )
        try:
            resp = await client.get(url, timeout=timeout)
            latency_ms = round((time.monotonic() - started) * 1000.0, 1)
            if resp.status_code == 200:
                models: List[str] = []
                try:
                    data = resp.json()
                    if isinstance(data, dict) and isinstance(data.get("data"), list):
                        models = [str(m.get("id")) for m in data["data"] if isinstance(m, dict) and m.get("id")]
                except Exception:
                    pass
                return {
                    "session_name": session_name,
                    "local_port": entry.local_port,
                    "remote_port": entry.remote_port,
                    "healthy": True,
                    "status": "connected",
                    "reason": "ok",
                    "latency_ms": latency_ms,
                    "models": models,
                }
            msg = f"Remote API via tunnel returned HTTP {resp.status_code}."
            entry.last_error = msg
            return {
                "session_name": session_name,
                "local_port": entry.local_port,
                "remote_port": entry.remote_port,
                "healthy": False,
                "status": entry.status,
                "reason": "upstream_http_error",
                "http_status": resp.status_code,
                "latency_ms": latency_ms,
                "detail": msg,
            }
        except httpx.TimeoutException:
            msg = (
                f"SSH tunnel TCP port 127.0.0.1:{entry.local_port} connected, but remote /v1/models "
                f"timed out after {timeout:.1f}s (likely half-open/stalled tunnel or remote server hung)."
            )
            entry.last_error = msg
            entry.logs.append(f"[tunnel] WARNING: {msg}")
            return {
                "session_name": session_name,
                "local_port": entry.local_port,
                "remote_port": entry.remote_port,
                "healthy": False,
                "status": "stalled",
                "reason": "upstream_timeout",
                "detail": msg,
            }
        except httpx.HTTPError as exc:
            msg = (
                f"SSH tunnel TCP port 127.0.0.1:{entry.local_port} accepted connection, "
                f"but remote server failed to respond ({exc}). Remote vLLM/Ollama may have crashed."
            )
            entry.last_error = msg
            entry.logs.append(f"[tunnel] WARNING: {msg}")
            return {
                "session_name": session_name,
                "local_port": entry.local_port,
                "remote_port": entry.remote_port,
                "healthy": False,
                "status": "degraded",
                "reason": "upstream_error",
                "detail": msg,
            }
        finally:
            if owns_client:
                await client.aclose()

    async def _watch_process(
        self,
        entry: _ManagedTunnel,
        proc: asyncio.subprocess.Process,
    ) -> None:
        code = await proc.wait()
        if entry.status != "stopped":
            entry.status = "error" if code != 0 else "stopped"
            if code != 0 and not entry.last_error:
                entry.last_error = f"SSH tunnel exited with status {code}"
            entry.logs.append(f"[tunnel] Process exited (code={code}).")

    async def stop_tunnel(self, session_name: str) -> Optional[TunnelInfo]:
        async with self._lock:
            return await self._stop_unlocked(session_name)

    async def _stop_unlocked(self, session_name: str) -> Optional[TunnelInfo]:
        entry = self._tunnels.get(session_name)
        if entry is None:
            return None

        entry.status = "stopped"
        proc = entry.process
        if proc and proc.returncode is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                await proc.wait()

        for task in (entry.watcher_task, entry.stderr_task):
            if task and not task.done():
                task.cancel()
        entry.logs.append("[tunnel] Tunnel stopped cleanly.")
        return entry.to_info()

    async def stop_all(self) -> None:
        async with self._lock:
            names = list(self._tunnels.keys())
            for name in names:
                await self._stop_unlocked(name)
