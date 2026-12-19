"""Unit tests for SSH tunnel command construction and TunnelManager lifecycle."""

import sys

import pytest

from backend.tunnel_manager import TunnelManager, build_ssh_tunnel_cmd


def test_build_ssh_tunnel_cmd_defaults():
    cmd = build_ssh_tunnel_cmd(
        session_name="llm-t4",
        local_port=18001,
        remote_port=8000,
        colab_bin="/home/karl/.local/bin/colab",
        ssh_bin="/usr/bin/ssh",
    )
    assert cmd[0] == "/usr/bin/ssh"
    assert "-N" in cmd
    assert "-T" in cmd
    assert "-L" in cmd
    idx = cmd.index("-L")
    assert cmd[idx + 1] == "127.0.0.1:18001:127.0.0.1:8000"

    proxy_opt = [arg for arg in cmd if arg.startswith("ProxyCommand=")][0]
    assert "/home/karl/.local/bin/colab ssh --proxy-mode -s llm-t4" in proxy_opt
    assert "--force" not in proxy_opt

    assert "TCPKeepAlive=yes" in cmd
    assert "ServerAliveInterval=15" in cmd
    assert "ServerAliveCountMax=3" in cmd
    assert "ConnectTimeout=15" in cmd
    assert "ExitOnForwardFailure=yes" in cmd
    assert "StrictHostKeyChecking=no" in cmd
    assert "UserKnownHostsFile=/dev/null" in cmd
    assert cmd[-1] == "root@colab-runtime"


def test_build_ssh_tunnel_cmd_with_force_and_identity():
    cmd = build_ssh_tunnel_cmd(
        session_name="llm-l4",
        local_port=18005,
        remote_port=11434,
        force=True,
        identity="/tmp/test_key",
        colab_bin="colab",
        ssh_bin="ssh",
    )
    proxy_opt = [arg for arg in cmd if arg.startswith("ProxyCommand=")][0]
    assert "--proxy-mode" in proxy_opt
    assert "--force" in proxy_opt
    assert "--identity /tmp/test_key" in proxy_opt
    assert "-i" in cmd
    assert "/tmp/test_key" in cmd


def test_build_ssh_tunnel_cmd_validation():
    with pytest.raises(ValueError):
        build_ssh_tunnel_cmd(session_name="", local_port=18000, remote_port=8000)
    with pytest.raises(ValueError):
        build_ssh_tunnel_cmd(session_name="s1", local_port=70000, remote_port=8000)


@pytest.mark.asyncio
async def test_tunnel_manager_lifecycle_with_mocked_process(monkeypatch):
    """Verify TunnelManager spawns, tracks, detects readiness, and cleanly terminates child process."""
    # Bind a dummy local TCP server in a child python subprocess to simulate an open SSH tunnel
    monkeypatch.setattr(
        "backend.tunnel_manager.build_ssh_tunnel_cmd",
        lambda **kw: [
            sys.executable,
            "-c",
            (
                "import socket, time\n"
                f"s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                f"s.bind(('127.0.0.1', {kw['local_port']})); s.listen(1)\n"
                "time.sleep(30)\n"
            ),
        ],
    )

    # Pick an ephemeral free port
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    mgr = TunnelManager()
    info = await mgr.start_tunnel(
        session_name="mock-sess",
        local_port=port,
        remote_port=8000,
        startup_wait_seconds=5.0,
    )
    assert info.status == "connected"
    assert info.pid is not None
    assert info.local_port == port
    assert port in mgr.active_local_ports()

    stopped = await mgr.stop_tunnel("mock-sess")
    assert stopped is not None
    assert stopped.status == "stopped"
    assert port not in mgr.active_local_ports()


@pytest.mark.asyncio
async def test_tunnel_probe_health_detects_healthy_and_half_open_stalled_tunnel(monkeypatch):
    """Verify probe_tunnel_health distinguishes healthy tunnels from half-open/stalled tunnels."""
    import socket
    import httpx

    monkeypatch.setattr(
        "backend.tunnel_manager.build_ssh_tunnel_cmd",
        lambda **kw: [
            sys.executable,
            "-c",
            (
                "import socket, time\n"
                "s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
                f"s.bind(('127.0.0.1', {kw['local_port']})); s.listen(5)\n"
                "conns = []\n"
                "for _ in range(5):\n"
                "    try:\n"
                "        s.settimeout(5.0)\n"
                "        c, _ = s.accept()\n"
                "        conns.append(c)\n"
                "    except Exception:\n"
                "        pass\n"
                "time.sleep(30)\n"
            ),
        ],
    )

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    mgr = TunnelManager()
    try:
        info = await mgr.start_tunnel(
            session_name="stalled-sess",
            local_port=port,
            remote_port=11434,
            startup_wait_seconds=5.0,
        )
        assert info.status == "connected"

        # 1. Real half-open / stalled behavior: TCP connects, HTTP never responds -> detected as stalled!
        stalled = await mgr.probe_tunnel_health("stalled-sess", timeout=0.6)
        assert stalled["healthy"] is False
        assert stalled["status"] == "stalled"
        assert stalled["reason"] == "upstream_timeout"
        assert "half-open" in stalled["detail"].lower() or "timed out" in stalled["detail"].lower()

        # 2. Healthy upstream via mocked HTTP client -> healthy=True with model list
        mock_ok = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"object": "list", "data": [{"id": "hermes3:8b"}]})
            )
        )
        try:
            healthy = await mgr.probe_tunnel_health("stalled-sess", timeout=2.0, http_client=mock_ok)
            assert healthy["healthy"] is True
            assert healthy["reason"] == "ok"
            assert healthy["models"] == ["hermes3:8b"]
        finally:
            await mock_ok.aclose()
    finally:
        await mgr.stop_all()
