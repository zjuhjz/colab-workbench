"""Unit and integration tests for Web / Orphan Colab Runtime Adoption (zero billable calls)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from httpx import ASGITransport, AsyncClient

from backend.colab_cli import ColabCLIClient, ColabCLIError, _resolve_colab_python
from backend.config import SecretsManager
from backend.main import create_app
from backend.models import ColabSession
from backend.state_store import StateStore
from tests.test_api_proxy import FakeColabClient, FakeTunnelManager


# ---------------------------------------------------------------------------
# Helpers: Fake `colab_cli` Python package for real subprocess adoption tests
# ---------------------------------------------------------------------------

def _write_fake_colab_cli_package(pkg_root: Path, state_file: Path, assignments_file: Path) -> None:
    """Create a minimal mock `colab_cli` package on disk to test _ADOPT_SESSION_SCRIPT end-to-end."""
    pkg = pkg_root / "colab_cli"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "state.py").write_text(
        """
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

@dataclass
class SessionState:
    name: str
    token: str
    url: str
    endpoint: str
    token_expires_at: Optional[datetime] = None
    variant: str = "DEFAULT"
    accelerator: str = "NONE"
    machine_shape: str = "STANDARD"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if isinstance(d.get("token_expires_at"), datetime):
            d["token_expires_at"] = d["token_expires_at"].isoformat()
        return d

class StateStore:
    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def list(self) -> Dict[str, SessionState]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        out: Dict[str, SessionState] = {}
        for k, v in raw.items():
            out[k] = SessionState(**v)
        return out

    def add(self, s: SessionState) -> None:
        data = {k: v.to_dict() for k, v in self.list().items()}
        data[s.name] = s.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
""",
        encoding="utf-8",
    )

    (pkg / "common.py").write_text(
        f"""
from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List

from colab_cli.state import StateStore

class Accelerator(Enum):
    NONE = "NONE"
    T4 = "T4"
    A100 = "A100"

class Variant(Enum):
    DEFAULT = 0
    GPU = 1
    TPU = 2

class Shape(Enum):
    STANDARD = 0
    HIGH_RAM = 1

@dataclass
class RuntimeProxyInfo:
    token: str
    url: str
    token_expires_in_seconds: int = 3600

    def expires_at(self) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=self.token_expires_in_seconds)

@dataclass
class ListedAssignment:
    endpoint: str
    accelerator: Accelerator
    variant: Variant
    machine_shape: Shape
    runtime_proxy_info: RuntimeProxyInfo

class _FakeClient:
    def __init__(self, assignments_path: Path) -> None:
        self.assignments_path = assignments_path

    def list_assignments(self) -> List[ListedAssignment]:
        if not self.assignments_path.exists():
            return []
        rows = json.loads(self.assignments_path.read_text(encoding="utf-8"))
        out = []
        for r in rows:
            out.append(
                ListedAssignment(
                    endpoint=r["endpoint"],
                    accelerator=Accelerator[r["accelerator"]],
                    variant=Variant[r["variant"]],
                    machine_shape=Shape[r["machine_shape"]],
                    runtime_proxy_info=RuntimeProxyInfo(
                        token=r["token"],
                        url=r["url"],
                    ),
                )
            )
        return out

class _FakeHistory:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path

    def log_event(self, session_name: str, event_type: str, data: Dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"session": session_name, "event_type": event_type, "data": data}}) + "\\n")

class _FakeState:
    def __init__(self) -> None:
        self.client = _FakeClient(Path({str(assignments_file)!r}))
        self.store = StateStore({str(state_file)!r})
        self.history = _FakeHistory(Path({str(state_file.parent / 'history.jsonl')!r}))

state = _FakeState()
""",
        encoding="utf-8",
    )


def _make_fake_colab_script(tmp_path: Path, python_path: str) -> Path:
    colab_script = tmp_path / "bin" / "colab"
    colab_script.parent.mkdir(parents=True, exist_ok=True)
    colab_script.write_text(f"#!{python_path}\nprint('colab')\n", encoding="utf-8")
    colab_script.chmod(colab_script.stat().st_mode | stat.S_IXUSR)
    return colab_script


# ---------------------------------------------------------------------------
# 1. _resolve_colab_python() tests
# ---------------------------------------------------------------------------

def test_resolve_colab_python_from_direct_shebang(tmp_path):
    fake_py = tmp_path / "venv" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_py.chmod(0o755)

    colab_script = _make_fake_colab_script(tmp_path, str(fake_py))
    assert _resolve_colab_python(str(colab_script)) == str(fake_py)


def test_resolve_colab_python_from_env_shebang(tmp_path):
    colab_script = tmp_path / "colab_env"
    colab_script.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
    colab_script.chmod(0o755)

    resolved = _resolve_colab_python(str(colab_script))
    assert os.path.isfile(resolved)
    assert os.access(resolved, os.X_OK)


def test_resolve_colab_python_sibling_fallback_and_missing_error(tmp_path):
    # Sibling python fallback when file has no valid shebang
    tool_dir = tmp_path / "tool" / "bin"
    tool_dir.mkdir(parents=True)
    sibling_py = tool_dir / "python"
    sibling_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sibling_py.chmod(0o755)
    colab_bin = tool_dir / "colab"
    colab_bin.write_text("not-a-shebang\n", encoding="utf-8")
    colab_bin.chmod(0o755)

    assert _resolve_colab_python(str(colab_bin)) == str(sibling_py)

    # Explicit non-existent colab path raises clear ColabCLIError
    with pytest.raises(ColabCLIError, match="Unable to locate Python interpreter"):
        _resolve_colab_python(str(tmp_path / "does-not-exist" / "colab"))


# ---------------------------------------------------------------------------
# 2. adopt_session() subprocess tests (success, no secret leak, idempotent, conflict, missing)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_adopt_session_lifecycle_and_secret_safety(tmp_path, monkeypatch):
    pkg_root = tmp_path / "mock_pkgs"
    state_file = tmp_path / "colab_store" / "sessions.json"
    assignments_file = tmp_path / "assignments.json"

    secret_token_a = "SUPER_SECRET_PROXY_TOKEN_A100_XYZ987"
    secret_url_a = "https://colab-proxy-secret.example.com/tun/m/m-s-a1003a7f?auth=secret123"
    secret_token_b = "SUPER_SECRET_PROXY_TOKEN_T4_ABC654"
    secret_url_b = "https://colab-proxy-secret.example.com/tun/m/m-s-t49c12?auth=secret456"

    assignments_file.write_text(
        json.dumps(
            [
                {
                    "endpoint": "m-s-a100-3a7f",
                    "accelerator": "A100",
                    "variant": "GPU",
                    "machine_shape": "HIGH_RAM",
                    "token": secret_token_a,
                    "url": secret_url_a,
                },
                {
                    "endpoint": "m-s-t4-9c12",
                    "accelerator": "T4",
                    "variant": "GPU",
                    "machine_shape": "STANDARD",
                    "token": secret_token_b,
                    "url": secret_url_b,
                },
            ]
        ),
        encoding="utf-8",
    )

    _write_fake_colab_cli_package(pkg_root, state_file, assignments_file)
    fake_colab = _make_fake_colab_script(tmp_path, sys.executable)

    existing_pypath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{pkg_root}{os.pathsep}{existing_pypath}" if existing_pypath else str(pkg_root))

    client = ColabCLIClient(colab_bin=str(fake_colab))

    # 1. Auto-named adoption succeeds and NEVER leaks token or url
    adopted = await client.adopt_session("m-s-a100-3a7f")
    assert adopted == {
        "name": "web-a100-3a7f",
        "endpoint": "m-s-a100-3a7f",
        "hardware": "A100",
        "shape": "HIGH_RAM",
        "variant": "GPU",
        "already_managed": False,
    }
    serialized = json.dumps(adopted)
    assert secret_token_a not in serialized
    assert secret_url_a not in serialized
    assert "token" not in adopted
    assert "url" not in adopted

    # Verify StateStore persisted full SessionState including credentials internally
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert "web-a100-3a7f" in saved
    assert saved["web-a100-3a7f"]["endpoint"] == "m-s-a100-3a7f"
    assert saved["web-a100-3a7f"]["token"] == secret_token_a
    assert saved["web-a100-3a7f"]["url"] == secret_url_a
    assert saved["web-a100-3a7f"]["accelerator"] == "A100"
    assert saved["web-a100-3a7f"]["machine_shape"] == "HIGH_RAM"

    # Verify history event logged
    history_lines = (state_file.parent / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert any(json.loads(line)["event_type"] == "session_adopted" for line in history_lines)

    # 2. Idempotent re-adopt of the same endpoint returns existing local name cleanly
    re_adopted = await client.adopt_session("m-s-a100-3a7f", name="ignored-different-name")
    assert re_adopted["name"] == "web-a100-3a7f"
    assert re_adopted["endpoint"] == "m-s-a100-3a7f"
    assert re_adopted["already_managed"] is True

    # 3. Name conflict rejection when requesting a name already used by a different endpoint
    with pytest.raises(ColabCLIError, match="already taken") as conflict_exc:
        await client.adopt_session("m-s-t4-9c12", name="web-a100-3a7f")
    assert conflict_exc.value.error_code == "name_conflict"

    # 4. Custom valid name succeeds for second endpoint
    adopted_t4 = await client.adopt_session("m-s-t4-9c12", name="my-web-t4")
    assert adopted_t4["name"] == "my-web-t4"
    assert adopted_t4["hardware"] == "T4"
    assert adopted_t4["already_managed"] is False
    assert secret_token_b not in json.dumps(adopted_t4)

    # 5. Missing endpoint on server returns clear not_found error
    with pytest.raises(ColabCLIError, match="no longer active") as not_found_exc:
        await client.adopt_session("m-s-gone-0000")
    assert not_found_exc.value.error_code == "not_found"

    # 6. Invalid requested names rejected upfront
    with pytest.raises(ValueError):
        await client.adopt_session("m-s-t4-9c12", name="?")
    with pytest.raises(ValueError):
        await client.adopt_session("m-s-t4-9c12", name="bad name!")


# ---------------------------------------------------------------------------
# 3. API route POST /api/colab/sessions/adopt & Deploy auto-adopt tests
# ---------------------------------------------------------------------------

class FakeAdoptableColabClient(FakeColabClient):
    """Extends FakeColabClient with in-memory orphan adoption behavior."""

    async def adopt_session(self, endpoint: str, name: Optional[str] = None) -> Dict[str, Any]:
        self.calls.append(("adopt", (endpoint, name)))
        match = next((s for s in self._sessions if s.endpoint == endpoint), None)
        if match is None:
            raise ColabCLIError(
                f"Endpoint '{endpoint}' is no longer active on Colab server.",
                returncode=1,
                error_code="not_found",
            )
        if not match.is_orphan:
            return {
                "name": match.name,
                "endpoint": match.endpoint,
                "hardware": match.hardware,
                "shape": match.shape,
                "variant": match.variant,
                "already_managed": True,
            }

        chosen = (name or "").strip()
        if chosen:
            if any((not s.is_orphan and s.name == chosen) for s in self._sessions):
                raise ColabCLIError(
                    f"Session name '{chosen}' is already taken.",
                    returncode=1,
                    error_code="name_conflict",
                )
        else:
            hw_slug = match.hardware.lower() if match.hardware != "NONE" else "cpu"
            ep_suffix = "".join(ch for ch in match.endpoint.lower() if ch.isalnum())[-4:]
            chosen = f"web-{hw_slug}-{ep_suffix}"

        match.name = chosen
        match.is_orphan = False
        return {
            "name": match.name,
            "endpoint": match.endpoint,
            "hardware": match.hardware,
            "shape": match.shape,
            "variant": match.variant,
            "already_managed": False,
        }


@pytest.mark.asyncio
async def test_api_adopt_session_route_and_sessions_sync(tmp_path):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeAdoptableColabClient(
        sessions=[
            ColabSession(name="cli-gpu", endpoint="m-s-cli111", hardware="L4", shape="STANDARD", variant="GPU"),
            ColabSession(
                name="?",
                endpoint="m-s-web3a7f",
                hardware="A100",
                shape="HIGHMEM",
                variant="GPU",
                is_orphan=True,
            ),
        ]
    )
    tunnels = FakeTunnelManager()

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # Before adopt: orphan shows as web_orphan
        r_before = await ac.get("/api/colab/sessions")
        assert r_before.status_code == 200
        orphan_row = next(s for s in r_before.json()["sessions"] if s["endpoint"] == "m-s-web3a7f")
        assert orphan_row["is_orphan"] is True
        assert orphan_row["source"] == "web_orphan"

        # Invalid name rejected with 422
        r_bad = await ac.post("/api/colab/sessions/adopt", json={"endpoint": "m-s-web3a7f", "name": "?"})
        assert r_bad.status_code == 422

        # Name conflict with existing session returns 409
        r_conflict = await ac.post(
            "/api/colab/sessions/adopt",
            json={"endpoint": "m-s-web3a7f", "name": "cli-gpu"},
        )
        assert r_conflict.status_code == 409

        # Missing endpoint returns 404
        r_missing = await ac.post("/api/colab/sessions/adopt", json={"endpoint": "m-s-missing"})
        assert r_missing.status_code == 404

        # Successful adoption
        r_ok = await ac.post("/api/colab/sessions/adopt", json={"endpoint": "m-s-web3a7f"})
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["ok"] is True
        assert body["session"]["name"] == "web-a100-3a7f"
        assert body["session"]["endpoint"] == "m-s-web3a7f"
        assert body["session"]["is_orphan"] is False
        assert body["session"]["source"] == "web_adopted"
        assert body["session"]["already_managed"] is False
        assert "token" not in body["session"]
        assert "url" not in body["session"]

        # Subsequent GET /api/colab/sessions shows it as a normal managed session with web_adopted badge
        r_after = await ac.get("/api/colab/sessions")
        assert r_after.status_code == 200
        adopted_row = next(s for s in r_after.json()["sessions"] if s["endpoint"] == "m-s-web3a7f")
        assert adopted_row["name"] == "web-a100-3a7f"
        assert adopted_row["is_orphan"] is False
        assert adopted_row["source"] == "web_adopted"

        # Idempotent re-adopt returns 200 with already_managed=True
        r_again = await ac.post("/api/colab/sessions/adopt", json={"endpoint": "m-s-web3a7f"})
        assert r_again.status_code == 200
        assert r_again.json()["session"]["name"] == "web-a100-3a7f"
        assert r_again.json()["session"]["already_managed"] is True


@pytest.mark.asyncio
async def test_deploy_pipeline_auto_adopts_orphan_web_endpoint(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    secrets = SecretsManager(tmp_path / ".env")
    colab = FakeAdoptableColabClient(
        sessions=[
            ColabSession(
                name="?",
                endpoint="m-s-web-9c12",
                hardware="T4",
                shape="STANDARD",
                variant="GPU",
                is_orphan=True,
            ),
            ColabSession(
                name="?",
                endpoint="m-s-web-77ef",
                hardware="A100",
                shape="HIGHMEM",
                variant="GPU",
                is_orphan=True,
            ),
        ]
    )
    tunnels = FakeTunnelManager()

    app = create_app(
        colab_client=colab,
        state_store=store,
        secrets_manager=secrets,
        tunnel_manager=tunnels,
    )

    async def _fake_verify(_self, local_port: int, retries: int = 10):
        return ["Qwen/Qwen2.5-7B-Instruct"]

    monkeypatch.setattr(app.state.deployer.__class__, "_verify_local_models", _fake_verify)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8787") as ac:
        # Case A: Explicit adopt_endpoint passed in DeployRequest
        r = await ac.post(
            "/api/deploy",
            json={
                "mode": "existing",
                "adopt_endpoint": "m-s-web-9c12",
                "config": {
                    "engine": "vllm",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "remote_port": 8000,
                    "set_as_active": True,
                },
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        snap: Dict[str, Any] = {}
        for _ in range(40):
            jr = await ac.get(f"/api/deploy/{job_id}")
            snap = jr.json()
            if snap["status"] in ("succeeded", "failed"):
                break
            await asyncio.sleep(0.05)

        assert snap["status"] == "succeeded", snap
        assert snap["session_name"] == "web-t4-9c12"
        step_keys = [st["key"] for st in snap["steps"]]
        assert step_keys[0] == "adopt"
        assert "接管网页端实例" in snap["steps"][0]["label"]
        assert all(st["status"] == "done" for st in snap["steps"])
        assert any("接管网页端实例" in line for line in snap["logs"])

        # Verify adopt happened BEFORE any remote_bash calls
        call_names = [c[0] for c in colab.calls]
        assert call_names.index("adopt") < call_names.index("remote_bash")

        # Deployment record & active gateway target use the newly adopted name
        assert store.get_active_session() == "web-t4-9c12"
        dep = store.get_deployment("web-t4-9c12")
        assert dep is not None
        assert dep.model_id == "Qwen/Qwen2.5-7B-Instruct"
        assert "web-t4-9c12" in store.list_adopted_sessions()

        # Case B: Orphan endpoint passed directly as session_name (fallback auto-detection)
        r2 = await ac.post(
            "/api/deploy",
            json={
                "mode": "existing",
                "session_name": "m-s-web-77ef",
                "config": {
                    "engine": "ollama",
                    "model_id": "qwen3:8b",
                    "remote_port": 11434,
                    "set_as_active": False,
                },
            },
        )
        assert r2.status_code == 200
        job_id_2 = r2.json()["job_id"]

        snap2: Dict[str, Any] = {}
        for _ in range(40):
            jr2 = await ac.get(f"/api/deploy/{job_id_2}")
            snap2 = jr2.json()
            if snap2["status"] in ("succeeded", "failed"):
                break
            await asyncio.sleep(0.05)

        assert snap2["status"] == "succeeded", snap2
        assert snap2["session_name"] == "web-a100-77ef"
        assert snap2["steps"][0]["key"] == "adopt"
        assert all(st["status"] == "done" for st in snap2["steps"])
        assert store.get_deployment("web-a100-77ef") is not None
