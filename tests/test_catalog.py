"""Tests for uncensored-first model catalog, favorite persistence, and HuggingFace live search."""

from __future__ import annotations

import httpx
import pytest
import yaml
from httpx import ASGITransport, AsyncClient

from backend.catalog import (
    ACCELERATOR_CATALOG,
    MODEL_PRESETS,
    VALID_ENGINES,
    VALID_FAMILIES,
    VALID_GPUS,
    VALID_HERMES_FITS,
    VALID_UNCENSORED_TYPES,
    build_hf_search_query,
    build_integration_snippets,
    parse_hf_model_item,
    select_ollama_gguf_tag,
)
from backend.config import SecretsManager
from backend.main import create_app
from backend.state_store import StateStore
from tests.test_api_proxy import FakeColabClient, FakeTunnelManager


EXPECTED_UNCENSORED_MODEL_IDS = {
    # DeepSeek
    "huihui_ai/deepseek-r1-abliterated:8b",
    "huihui_ai/deepseek-r1-abliterated:14b",
    "Orion-zhen/DeepSeek-R1-Distill-Qwen-32B-abliterated-AWQ",
    "huihui_ai/deepseek-r1-abliterated:32b",
    "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-32B-abliterated-GGUF:Q4_K_M",
    "hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q4_K_M",
    "huihui-ai/DeepSeek-R1-Distill-Qwen-32B-abliterated",
    # Qwen
    "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
    "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q4_K_M",
    "hf.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF:Q4_K_M",
    "hf.co/mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-GGUF:Q4_K_M",
    "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
    "hf.co/mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF:Q4_K_M",
    # Hermes
    "hermes3:8b",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "hf.co/NousResearch/Hermes-4.3-36B-GGUF:Q4_K_M",
    # Dolphin / Gemma / gpt-oss
    "hf.co/dphn/Dolphin3.0-Llama3.1-8B-GGUF:Q4_K_M",
    "dphn/dolphin-2.9.1-yi-1.5-34b",
    "huihui-ai/Huihui-gpt-oss-20b-mxfp4-abliterated-v2",
    "huihui-ai/Huihui-gemma-4-12B-it-abliterated",
}

REQUIRED_DEFAULTS_KEYS = {
    "gpu",
    "high_mem",
    "max_model_len",
    "dtype",
    "quantization",
    "gpu_memory_utilization",
    "enable_auto_tool_choice",
    "tool_call_parser",
    "extra_args",
    "session_prefix",
}


def test_uncensored_catalog_metadata_integrity():
    assert len(MODEL_PRESETS) >= 21

    accel_map = {a["id"]: a for a in ACCELERATOR_CATALOG}
    seen_ids = set()
    uncensored_model_ids = set()
    standard_presets = []
    covered_gpus = set()

    for preset in MODEL_PRESETS:
        pid = preset["id"]
        assert pid and pid not in seen_ids, f"Duplicate or empty preset id: {pid}"
        seen_ids.add(pid)

        assert preset["name"].strip()
        assert preset["model_id"].strip()
        assert preset["family"] in VALID_FAMILIES, f"Invalid family on {pid}"
        assert preset["uncensored_type"] in VALID_UNCENSORED_TYPES, f"Invalid uncensored_type on {pid}"
        assert preset["engine"] in VALID_ENGINES, f"Invalid engine on {pid}"
        assert preset["recommended_gpu"] in VALID_GPUS, f"Invalid recommended_gpu on {pid}"
        assert isinstance(preset["vram_gb"], (int, float)) and preset["vram_gb"] > 0
        assert isinstance(preset["capabilities"], list) and len(preset["capabilities"]) >= 2
        assert all(isinstance(c, str) and c.strip() for c in preset["capabilities"])
        assert preset["hermes_fit"] in VALID_HERMES_FITS, f"Invalid hermes_fit on {pid}"
        assert isinstance(preset["hermes_note"], str) and preset["hermes_note"].strip()
        assert isinstance(preset["summary"], str) and preset["summary"].strip()

        defaults = preset["defaults"]
        assert isinstance(defaults, dict)
        missing_keys = REQUIRED_DEFAULTS_KEYS - set(defaults.keys())
        assert not missing_keys, f"Preset {pid} missing defaults keys: {missing_keys}"
        assert defaults["gpu"] in VALID_GPUS
        assert isinstance(defaults["high_mem"], bool)
        assert isinstance(defaults["session_prefix"], str) and defaults["session_prefix"].strip()

        # L4 in Colab does not support --high-mem
        if not accel_map[defaults["gpu"]]["supports_high_mem"]:
            assert defaults["high_mem"] is False, f"Preset {pid} sets high_mem=True on {defaults['gpu']}"

        covered_gpus.add(preset["recommended_gpu"])
        if preset["uncensored_type"] == "standard":
            standard_presets.append(preset)
        else:
            uncensored_model_ids.add(preset["model_id"])

    missing_required = EXPECTED_UNCENSORED_MODEL_IDS - uncensored_model_ids
    assert not missing_required, f"Missing verified uncensored models: {missing_required}"
    assert len(standard_presets) >= 2
    assert set(VALID_GPUS).issubset(covered_gpus)


def test_build_hf_search_query_biasing():
    assert build_hf_search_query("", uncensored_only=True) == "abliterated"
    assert build_hf_search_query("DeepSeek", uncensored_only=True) == "DeepSeek abliterated"
    assert build_hf_search_query("Qwen3 abliterated", uncensored_only=True) == "Qwen3 abliterated"
    assert build_hf_search_query("Llama uncensored", uncensored_only=True) == "Llama uncensored"
    assert build_hf_search_query("Dolphin 3.0", uncensored_only=True) == "Dolphin 3.0"
    assert build_hf_search_query("Hermes 4", uncensored_only=True) == "Hermes 4"
    assert build_hf_search_query("Qwen3", uncensored_only=False) == "Qwen3"
    assert build_hf_search_query("", uncensored_only=False) == ""


def test_parse_hf_model_item_format_detection():
    gguf_card = parse_hf_model_item(
        {
            "id": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
            "downloads": 12345,
            "likes": 89,
            "lastModified": "2026-03-01T12:00:00.000Z",
            "tags": ["gguf", "text-generation", "arxiv:2501.00001"],
        }
    )
    assert gguf_card["detected_format"] == "gguf"
    assert gguf_card["suggested_engine"] == "ollama"
    assert gguf_card["deploy_target"] == "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q4_K_M"
    assert "arxiv:2501.00001" not in gguf_card["tags"]

    st_card = parse_hf_model_item(
        {
            "id": "NousResearch/Hermes-3-Llama-3.1-8B",
            "downloads": 54321,
            "likes": 456,
            "lastModified": "2026-02-20T00:00:00.000Z",
            "tags": ["safetensors", "transformers", "llama"],
        }
    )
    assert st_card["detected_format"] == "safetensors"
    assert st_card["suggested_engine"] == "vllm"
    assert st_card["deploy_target"] == "NousResearch/Hermes-3-Llama-3.1-8B"


def test_select_ollama_gguf_tag_and_warnings():
    # 1. Repo without Q4_K_M (e.g. only Q4_K, Q6_K, Q8_0) must pick a valid standard quant (Q6_K), not Q4_K_M
    tag, sharded = select_ollama_gguf_tag(
        [
            {"rfilename": "model-Q4_K.gguf"},
            {"rfilename": "model-Q6_K.gguf"},
            {"rfilename": "model-Q8_0.gguf"},
            {"rfilename": "mmproj-model-f16.gguf"},
        ]
    )
    assert tag == "Q6_K"
    assert sharded is False

    # 2. Repo with only non-standard single-file quant falls back to :latest (avoids 400 invalid tag)
    tag2, sharded2 = select_ollama_gguf_tag(
        [{"rfilename": "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q4_K.gguf"}]
    )
    assert tag2 == "latest"
    assert sharded2 is False

    # 3. Repo with only sharded GGUFs flags sharded_only=True and warns in parse_hf_model_item
    sharded_card = parse_hf_model_item(
        {
            "id": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "UD-Q4_K_M/model-00001-of-00002.gguf"},
                {"rfilename": "UD-Q4_K_M/model-00002-of-00002.gguf"},
                {"rfilename": "mmproj-BF16.gguf"},
            ],
        }
    )
    assert sharded_card["deploy_target"] == "hf.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
    assert sharded_card["ollama_pull_warning"] and "分片" in sharded_card["ollama_pull_warning"]

    # 4. Huge 284B GGUF repo surfaces size_warning and does not append non-existent :Q4_K_M
    huge_card = parse_hf_model_item(
        {
            "id": "huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF",
            "tags": ["gguf"],
            "gguf": {"total": 284334567511},
            "siblings": [
                {"rfilename": "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q2_K.gguf"},
                {"rfilename": "Huihui-DeepSeek-V4-Flash-BF16-abliterated-ds4-Q4_K.gguf"},
            ],
        }
    )
    assert huge_card["deploy_target"] == "hf.co/huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF:Q2_K"
    assert huge_card["estimated_params_b"] == 284.3
    assert huge_card["size_warning"] and "284.3B" in huge_card["size_warning"]


def test_state_store_favorites_persistence(tmp_path):
    state_file = tmp_path / "state.json"
    store = StateStore(state_file)
    assert store.get_favorite_presets() == []

    added, favs = store.toggle_favorite_preset("vllm-qwen38-27b-abliterated")
    assert added is True
    assert favs == ["vllm-qwen38-27b-abliterated"]

    added2, favs2 = store.toggle_favorite_preset("vllm-hermes-3-llama-3.1-8b")
    assert added2 is True
    assert favs2 == ["vllm-qwen38-27b-abliterated", "vllm-hermes-3-llama-3.1-8b"]

    # Reload from disk to verify persistence
    reloaded = StateStore(state_file)
    assert reloaded.get_favorite_presets() == [
        "vllm-qwen38-27b-abliterated",
        "vllm-hermes-3-llama-3.1-8b",
    ]

    removed, favs3 = reloaded.toggle_favorite_preset("vllm-qwen38-27b-abliterated")
    assert removed is False
    assert favs3 == ["vllm-hermes-3-llama-3.1-8b"]

    reloaded2 = StateStore(state_file)
    assert reloaded2.get_favorite_presets() == ["vllm-hermes-3-llama-3.1-8b"]


@pytest.mark.asyncio
async def test_favorites_toggle_api_and_catalog_response(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    app = create_app(
        colab_client=FakeColabClient(),
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=FakeTunnelManager(),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.get("/api/catalog")
        assert r.status_code == 200
        assert r.json()["favorites"] == []

        r = await ac.post(
            "/api/catalog/favorites/toggle",
            json={"preset_id": "vllm-deepseek-r1-32b-abliterated-awq"},
        )
        assert r.status_code == 200
        assert r.json() == {
            "preset_id": "vllm-deepseek-r1-32b-abliterated-awq",
            "is_favorite": True,
            "favorites": ["vllm-deepseek-r1-32b-abliterated-awq"],
        }

        r = await ac.get("/api/catalog")
        assert r.json()["favorites"] == ["vllm-deepseek-r1-32b-abliterated-awq"]

        # Toggle off
        r = await ac.post(
            "/api/catalog/favorites/toggle",
            json={"preset_id": "vllm-deepseek-r1-32b-abliterated-awq"},
        )
        assert r.status_code == 200
        assert r.json()["is_favorite"] is False
        assert r.json()["favorites"] == []

        # Empty preset_id rejected
        r = await ac.post("/api/catalog/favorites/toggle", json={"preset_id": "   "})
        assert r.status_code == 422


@pytest.mark.asyncio
async def test_hf_search_endpoint_gguf_safetensors_and_uncensored_query(tmp_path):
    captured_requests: list[httpx.Request] = []

    mock_hf_items = [
        {
            "id": "huihui-ai/Huihui-DeepSeek-R1-abliterated-GGUF",
            "downloads": 88000,
            "likes": 320,
            "lastModified": "2026-04-01T08:00:00.000Z",
            "tags": ["gguf", "deepseek", "text-generation"],
        },
        {
            "id": "Orion-zhen/DeepSeek-R1-Distill-Qwen-32B-abliterated",
            "downloads": 42000,
            "likes": 210,
            "lastModified": "2026-03-15T08:00:00.000Z",
            "tags": ["safetensors", "transformers", "qwen2"],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json=mock_hf_items)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    secrets.update(hf_token="hf_test_token_9999")

    app = create_app(
        colab_client=FakeColabClient(),
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=FakeTunnelManager(),
        http_client=mock_http,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # 1. Default uncensored_only=true appends "abliterated" & returns both formats
        r = await ac.get("/api/catalog/hf-search", params={"q": "DeepSeek", "uncensored_only": "true", "format": "all"})
        assert r.status_code == 200
        body = r.json()
        assert body["effective_query"] == "DeepSeek abliterated"
        assert body["count"] == 2
        assert body["results"][0]["detected_format"] == "gguf"
        assert body["results"][0]["suggested_engine"] == "ollama"
        assert body["results"][0]["deploy_target"] == "hf.co/huihui-ai/Huihui-DeepSeek-R1-abliterated-GGUF:Q4_K_M"
        assert body["results"][1]["detected_format"] == "safetensors"
        assert body["results"][1]["suggested_engine"] == "vllm"
        assert body["results"][1]["deploy_target"] == "Orion-zhen/DeepSeek-R1-Distill-Qwen-32B-abliterated"
        assert captured_requests[-1].headers.get("authorization") == "Bearer hf_test_token_9999"
        assert captured_requests[-1].url.params.get("search") == "DeepSeek abliterated"

        # 2. Format filter: gguf only
        r = await ac.get("/api/catalog/hf-search", params={"q": "DeepSeek abliterated", "format": "gguf"})
        assert r.status_code == 200
        body = r.json()
        assert body["effective_query"] == "DeepSeek abliterated"
        assert body["count"] == 1
        assert body["results"][0]["detected_format"] == "gguf"
        assert captured_requests[-1].url.params.get("filter") == "gguf"

        # 3. Format filter: safetensors only + uncensored_only=false
        r = await ac.get(
            "/api/catalog/hf-search",
            params={"q": "DeepSeek", "uncensored_only": "false", "format": "safetensors"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["effective_query"] == "DeepSeek"
        assert body["count"] == 1
        assert body["results"][0]["detected_format"] == "safetensors"
        assert body["results"][0]["suggested_engine"] == "vllm"

        # 4. Invalid format rejected with 400
        r = await ac.get("/api/catalog/hf-search", params={"q": "DeepSeek", "format": "onnx"})
        assert r.status_code == 400

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_hf_search_endpoint_graceful_network_errors(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")

    # 1. Timeout exception
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    http_timeout = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    app_timeout = create_app(
        colab_client=FakeColabClient(),
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=FakeTunnelManager(),
        http_client=http_timeout,
    )
    async with AsyncClient(transport=ASGITransport(app=app_timeout), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.get("/api/catalog/hf-search", params={"q": "Qwen3"})
        assert r.status_code == 502
        data = r.json()
        assert data["results"] == []
        assert "超时" in data["error"]
    await http_timeout.aclose()

    # 2. Connection error
    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS failed", request=request)

    http_conn = httpx.AsyncClient(transport=httpx.MockTransport(conn_err_handler))
    app_conn = create_app(
        colab_client=FakeColabClient(),
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=FakeTunnelManager(),
        http_client=http_conn,
    )
    async with AsyncClient(transport=ASGITransport(app=app_conn), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.get("/api/catalog/hf-search", params={"q": "Qwen3"})
        assert r.status_code == 502
        data = r.json()
        assert data["results"] == []
        assert data["error"]
    await http_conn.aclose()

    # 3. Upstream HTTP 503
    def status_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable", request=request)

    http_status = httpx.AsyncClient(transport=httpx.MockTransport(status_err_handler))
    app_status = create_app(
        colab_client=FakeColabClient(),
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=FakeTunnelManager(),
        http_client=http_status,
    )
    async with AsyncClient(transport=ASGITransport(app=app_status), base_url="http://127.0.0.1:8787") as ac:
        r = await ac.get("/api/catalog/hf-search", params={"q": "Qwen3"})
        assert r.status_code == 502
        data = r.json()
        assert data["results"] == []
        assert "503" in data["error"]
    await http_status.aclose()


def test_t4_ollama_hermes3_preset_and_hf_gguf_notes():
    by_id = {p["id"]: p for p in MODEL_PRESETS}
    hermes_t4 = by_id["ollama-hermes-3-llama-3.1-8b-gguf"]
    assert hermes_t4["engine"] == "ollama"
    assert hermes_t4["model_id"] == "hermes3:8b"
    assert hermes_t4["recommended_gpu"] == "T4"
    assert "T4" in hermes_t4["recommended_gpus"]
    assert any("Tool Calling" in cap for cap in hermes_t4["capabilities"])
    assert "原生 Tool Calling" in hermes_t4["hermes_note"]
    assert "{{ .Tools }}" in hermes_t4["hermes_note"]

    # Every raw hf.co/ Ollama preset must clearly note the proxy pure-chat fallback
    hf_ollama_presets = [
        p for p in MODEL_PRESETS if p["engine"] == "ollama" and p["model_id"].startswith("hf.co/")
    ]
    assert len(hf_ollama_presets) >= 6
    for preset in hf_ollama_presets:
        note = preset["hermes_note"]
        assert "纯对话" in note, f"{preset['id']} missing pure-chat fallback note"
        assert "hermes3:8b" in note, f"{preset['id']} should point to hermes3:8b for native tools"
        assert "vLLM" in note, f"{preset['id']} should mention vLLM for native tools"


def test_build_integration_snippets_hermes_cli_and_providers_yaml():
    snippets = build_integration_snippets(
        base_url="http://127.0.0.1:8787/v1",
        model_id="hermes3:8b",
        engine="ollama",
        api_key_required=False,
    )

    cli = snippets["hermes_cli"]
    # Way 1: exact verified hermes chat command with --base-url / --api-key / --model
    assert "hermes chat --provider custom" in cli
    assert '--base-url "http://127.0.0.1:8787/v1"' in cli
    assert '--api-key "colab-workbench-local"' in cli
    assert '--model "hermes3:8b"' in cli

    # Must NOT emit the broken OPENAI_BASE_URL=... hermes --provider custom form
    assert "OPENAI_BASE_URL=" not in cli
    assert "hermes --provider custom" not in cli
    assert "hermes \\\n  --provider custom" not in cli

    # Way 2: named provider providers.colab + model_aliases + launch commands
    assert "providers:" in cli
    assert "model_aliases:" in cli
    assert "hermes chat --provider colab" in cli
    assert "/model colab" in cli

    # Extract commented YAML block from hermes_cli and verify it is valid YAML
    cli_yaml_lines = []
    in_yaml = False
    for line in cli.splitlines():
        if line.startswith("# providers:"):
            in_yaml = True
        if in_yaml:
            if line.startswith("# ") and not line.startswith("# 添加后"):
                cli_yaml_lines.append(line[2:])
            elif line == "#":
                cli_yaml_lines.append("")
            else:
                break
    parsed_cli_yaml = yaml.safe_load("\n".join(cli_yaml_lines))
    assert isinstance(parsed_cli_yaml, dict)
    assert parsed_cli_yaml["providers"]["colab"] == {
        "base_url": "http://127.0.0.1:8787/v1",
        "api_key": "colab-workbench-local",
        "default_model": "hermes3:8b",
    }
    assert parsed_cli_yaml["model_aliases"]["colab"] == {
        "model": "hermes3:8b",
        "provider": "custom",
        "base_url": "http://127.0.0.1:8787/v1",
        "api_key": "colab-workbench-local",
    }

    # Way 3: hermes config set warning with all 4 keys
    for key in ("model.provider", "model.base_url", "model.api_key", "model.default"):
        assert key in cli

    # hermes_alias_yaml must be valid YAML containing both providers.colab and model_aliases.colab
    parsed_alias = yaml.safe_load(snippets["hermes_alias_yaml"])
    assert parsed_alias["providers"]["colab"]["base_url"] == "http://127.0.0.1:8787/v1"
    assert parsed_alias["providers"]["colab"]["api_key"] == "colab-workbench-local"
    assert parsed_alias["providers"]["colab"]["default_model"] == "hermes3:8b"
    assert parsed_alias["model_aliases"]["colab"]["provider"] == "custom"
    assert parsed_alias["model_aliases"]["colab"]["model"] == "hermes3:8b"

    # hermes_config_yaml must be valid YAML with provider custom + ollama_num_ctx >= 64000 (65536)
    parsed_cfg = yaml.safe_load(snippets["hermes_config_yaml"])
    assert parsed_cfg["model"]["provider"] == "custom"
    assert parsed_cfg["model"]["base_url"] == "http://127.0.0.1:8787/v1"
    assert parsed_cfg["model"]["api_key"] == "colab-workbench-local"
    assert parsed_cfg["model"]["default"] == "hermes3:8b"
    assert parsed_cfg["model"]["ollama_num_ctx"] == 65536


def test_catalog_vram_calibrated_against_real_colab_usable_vram():
    """Ensure presets that exceed real Colab T4 (14.5 GiB) or L4 (22.5 GiB) usable VRAM do not recommend them."""
    accel_by_id = {a["id"]: a for a in ACCELERATOR_CATALOG}
    assert accel_by_id["T4"]["usable_vram_gb"] == pytest.approx(14.5)
    assert accel_by_id["L4"]["usable_vram_gb"] == pytest.approx(22.5)
    assert accel_by_id["A100"]["usable_vram_gb"] == pytest.approx(39.5)
    assert accel_by_id["H100"]["usable_vram_gb"] == pytest.approx(79.0)

    by_id = {p["id"]: p for p in MODEL_PRESETS}
    # Models > 22.5 GiB must NOT recommend L4 (would trigger OOM or silent Ollama CPU offload)
    for pid in (
        "ollama-deepseek-r1-abliterated-32b",
        "ollama-qwen4-35b-a3b-abliterated-moe",
        "ollama-qwen36-35b-a3b-abliterated-moe",
        "vllm-gemma-4-12b-abliterated",
    ):
        preset = by_id[pid]
        assert preset["vram_gb"] > 22.5, f"{pid} should reflect >22.5 GiB total VRAM"
        assert "L4" not in preset["recommended_gpus"], f"{pid} should not recommend L4 (22.5 GiB usable)"
        assert preset["recommended_gpu"] == "A100"

    # Any preset recommending T4 must fit T4 14.5 GiB usable VRAM; any recommending L4 must fit L4 22.5 GiB
    for preset in MODEL_PRESETS:
        if "T4" in preset["recommended_gpus"]:
            assert preset["vram_gb"] <= 13.5, f"{preset['id']} recommends T4 but needs {preset['vram_gb']} GB"
        if "L4" in preset["recommended_gpus"]:
            assert preset["vram_gb"] <= 21.5, f"{preset['id']} recommends L4 but needs {preset['vram_gb']} GB"
