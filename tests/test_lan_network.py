"""Tests for LAN default binding, IPv4 detection/filtering, CORS, and dynamic /api/integrations."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from backend.catalog import build_integration_snippets
from backend.config import (
    DEFAULT_HOST,
    PROJECT_ROOT,
    SecretsManager,
    build_network_info,
    classify_ipv4_addresses,
    detect_network_addresses,
    resolve_bind_host,
    resolve_bind_port,
)
from backend.main import create_app, format_startup_banner
from backend.models import ColabSession, DeploymentRecord
from backend.state_store import StateStore
from backend.tunnel_manager import build_ssh_tunnel_cmd
from tests.test_api_proxy import FakeColabClient, FakeTunnelManager, _make_mock_upstream_client


def test_default_bind_host_is_all_interfaces(monkeypatch):
    assert DEFAULT_HOST == "0.0.0.0"
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("COLAB_WORKBENCH_HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("COLAB_WORKBENCH_PORT", raising=False)

    assert resolve_bind_host() == "0.0.0.0"
    assert resolve_bind_port() == 8787

    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "18787")
    assert resolve_bind_host() == "127.0.0.1"
    assert resolve_bind_port() == 18787


def test_lan_ip_filtering_and_vpn_separation():
    sample_ips = [
        "127.0.0.1",
        "127.0.1.1",
        "169.254.10.20",
        "198.18.0.1",  # Clash / Mihomo Meta TUN
        "198.19.12.34",  # 198.18.0.0/15 upper half
        "100.103.116.41",  # Tailscale CGNAT 100.64.0.0/10
        "172.17.0.1",  # Docker bridge RFC1918
        "10.0.0.55",  # RFC1918 10/8
        "192.168.0.121",  # RFC1918 192.168/16 (preferred primary)
        "192.168.0.121",  # duplicate
        "0.0.0.0",
        "not-an-ip",
    ]

    result = classify_ipv4_addresses(sample_ips)

    assert result["primary_lan_ip"] == "192.168.0.121"
    assert result["lan_ips"] == ["192.168.0.121", "10.0.0.55", "172.17.0.1"]
    assert result["vpn_ips"] == ["100.103.116.41"]

    # Ensure excluded ranges never appear in either list
    all_returned = set(result["lan_ips"]) | set(result["vpn_ips"])
    assert "127.0.0.1" not in all_returned
    assert "169.254.10.20" not in all_returned
    assert "198.18.0.1" not in all_returned
    assert "198.19.12.34" not in all_returned
    assert "0.0.0.0" not in all_returned


def test_detect_network_addresses_and_build_network_info():
    detected = detect_network_addresses(
        ["127.0.0.1", "198.18.0.1", "10.10.1.8", "100.64.0.9"]
    )
    assert detected["primary_lan_ip"] == "10.10.1.8"
    assert detected["lan_ips"] == ["10.10.1.8"]
    assert detected["vpn_ips"] == ["100.64.0.9"]

    lan_info = build_network_info(bind_host="0.0.0.0", port=18787, detected=detected)
    assert lan_info == {
        "bind_host": "0.0.0.0",
        "port": 18787,
        "lan_enabled": True,
        "local_url": "http://127.0.0.1:18787",
        "lan_urls": ["http://10.10.1.8:18787"],
        "primary_lan_url": "http://10.10.1.8:18787",
        "vpn_urls": ["http://100.64.0.9:18787"],
    }

    local_only = build_network_info(bind_host="127.0.0.1", port=8787, detected=detected)
    assert local_only["lan_enabled"] is False
    assert local_only["bind_host"] == "127.0.0.1"
    assert local_only["local_url"] == "http://127.0.0.1:8787"


def test_build_integration_snippets_with_custom_base_url():
    snippets = build_integration_snippets(
        base_url="http://192.168.0.121:8787",
        model_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        engine="vllm",
        api_key_required=False,
    )
    expected_v1 = "http://192.168.0.121:8787/v1"
    for key in ("hermes_config_yaml", "hermes_alias_yaml", "hermes_cli", "curl", "python_sdk", "generic_env"):
        assert expected_v1 in snippets[key], f"Missing {expected_v1} in {key}"

    # Also accepts a URL that already includes /v1 without doubling it
    snippets_v1 = build_integration_snippets(
        base_url="http://192.168.0.121:8787/v1/",
        model_id="qwen3:8b",
        engine="ollama",
        api_key_required=True,
    )
    assert "http://192.168.0.121:8787/v1/v1" not in snippets_v1["curl"]
    assert 'base_url: "http://192.168.0.121:8787/v1"' in snippets_v1["hermes_config_yaml"]
    assert "<YOUR_WORKBENCH_API_KEY>" in snippets_v1["python_sdk"]


def test_ssh_tunnel_remains_loopback_only():
    cmd = build_ssh_tunnel_cmd(
        session_name="gpu-lan-test",
        local_port=18005,
        remote_port=8000,
        colab_bin="/usr/bin/colab",
        ssh_bin="/usr/bin/ssh",
    )
    l_idx = cmd.index("-L")
    assert cmd[l_idx + 1] == "127.0.0.1:18005:127.0.0.1:8000"


def test_startup_banner_contains_local_and_lan_urls(monkeypatch):
    monkeypatch.setattr(
        "backend.config._discover_host_ipv4_addresses",
        lambda: ["127.0.0.1", "192.168.0.121", "198.18.0.1", "100.103.116.41"],
    )
    banner = format_startup_banner("0.0.0.0", 18787)
    assert "http://127.0.0.1:18787" in banner
    assert "http://192.168.0.121:18787" in banner
    assert "http://192.168.0.121:18787/v1" in banner
    assert "http://100.103.116.41:18787" in banner
    assert "198.18.0.1" not in banner


@pytest.mark.asyncio
async def test_health_catalog_network_cors_and_integrations_api(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "backend.config._discover_host_ipv4_addresses",
        lambda: ["127.0.0.1", "192.168.0.121", "198.18.0.1", "100.103.116.41"],
    )

    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeColabClient(
        sessions=[ColabSession(name="sess-lan", endpoint="m-s-lan", hardware="L4")]
    )
    tunnels = FakeTunnelManager()
    mock_http = _make_mock_upstream_client()

    await tunnels.start_tunnel(session_name="sess-lan", local_port=18001, remote_port=8000)
    store.upsert_deployment(
        DeploymentRecord(
            session_name="sess-lan",
            engine="vllm",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            remote_port=8000,
            local_port=18001,
        )
    )
    store.set_active_session("sess-lan")

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
        http_client=mock_http,
        bind_host="0.0.0.0",
        bind_port=18787,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:18787") as ac:
        # 1. /api/health exposes network metadata
        r = await ac.get("/api/health")
        assert r.status_code == 200
        health = r.json()
        assert health["bind_host"] == "0.0.0.0"
        assert health["port"] == 18787
        assert health["lan_enabled"] is True
        assert health["local_url"] == "http://127.0.0.1:18787"
        assert health["primary_lan_url"] == "http://192.168.0.121:18787"
        assert health["lan_urls"] == ["http://192.168.0.121:18787"]
        assert health["vpn_urls"] == ["http://100.103.116.41:18787"]
        assert health["network"]["primary_lan_url"] == "http://192.168.0.121:18787"

        # 2. /api/catalog and /api/network expose identical network info
        r_cat = await ac.get("/api/catalog")
        assert r_cat.status_code == 200
        assert r_cat.json()["network"] == health["network"]

        r_net = await ac.get("/api/network")
        assert r_net.status_code == 200
        assert r_net.json() == health["network"]

        # 3. CORS preflight OPTIONS and GET on /v1/models
        opt = await ac.options(
            "/v1/models",
            headers={
                "Origin": "http://192.168.0.99:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") in ("*", "http://192.168.0.99:3000")
        assert "GET" in opt.headers.get("access-control-allow-methods", "")

        get_models = await ac.get(
            "/v1/models",
            headers={"Origin": "http://192.168.0.99:3000"},
        )
        assert get_models.status_code == 200
        assert get_models.headers.get("access-control-allow-origin") == "*"

        # 4. /api/integrations honors incoming Request Host header (LAN device access)
        r_host = await ac.get(
            "/api/integrations",
            headers={"Host": "192.168.0.121:18787"},
        )
        assert r_host.status_code == 200
        body_host = r_host.json()
        assert body_host["gateway_base_url"] == "http://192.168.0.121:18787/v1"
        assert 'base_url: "http://192.168.0.121:18787/v1"' in body_host["snippets"]["hermes_config_yaml"]
        assert 'base_url="http://192.168.0.121:18787/v1"' in body_host["snippets"]["python_sdk"]
        assert "http://192.168.0.121:18787/v1/models" in body_host["snippets"]["curl"]
        assert 'OPENAI_BASE_URL="http://192.168.0.121:18787/v1"' in body_host["snippets"]["generic_env"]

        # 5. /api/integrations honors explicit ?base_url=... override
        r_custom = await ac.get(
            "/api/integrations",
            params={"base_url": "http://100.103.116.41:18787"},
        )
        assert r_custom.status_code == 200
        body_custom = r_custom.json()
        assert body_custom["gateway_base_url"] == "http://100.103.116.41:18787/v1"
        assert 'base_url: "http://100.103.116.41:18787/v1"' in body_custom["snippets"]["hermes_alias_yaml"]
        assert "http://100.103.116.41:18787/v1/chat/completions" in body_custom["snippets"]["curl"]

    await mock_http.aclose()


def test_static_frontend_dom_ids_exist_in_html():
    html_text = (Path(PROJECT_ROOT) / "static" / "index.html").read_text(encoding="utf-8")
    js_text = (Path(PROJECT_ROOT) / "static" / "app.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'\bid="([^"]+)"', html_text))
    js_referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', js_text))

    missing = sorted(js_referenced_ids - html_ids)
    assert not missing, f"app.js references DOM IDs missing in index.html: {missing}"
