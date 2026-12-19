"""Persistent local JSON state store (data/state.json) for Colab LLM Workbench."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import DEFAULT_STATE_FILE, DEFAULT_TUNNEL_PORT_START
from backend.models import (
    DeploymentRecord,
    GpuInspectResult,
    NotificationSettings,
    WorkbenchState,
    utc_now_iso,
)


def _is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


class StateStore:
    """Thread-safe JSON file store for workbench deployments and active gateway target."""

    def __init__(self, state_file: Path = DEFAULT_STATE_FILE) -> None:
        self.state_file = state_file
        self._lock = threading.RLock()
        self._state = self._load()

    def _load(self) -> WorkbenchState:
        if not self.state_file.exists():
            return WorkbenchState(next_local_port=DEFAULT_TUNNEL_PORT_START)
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            return WorkbenchState.model_validate(raw)
        except Exception:
            return WorkbenchState(next_local_port=DEFAULT_TUNNEL_PORT_START)

    def _save(self) -> None:
        self._state.updated_at = utc_now_iso()
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(
            self._state.model_dump_json(indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.state_file)

    def snapshot(self) -> WorkbenchState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def get_active_session(self) -> Optional[str]:
        with self._lock:
            return self._state.active_session

    def set_active_session(self, session_name: Optional[str]) -> Optional[str]:
        with self._lock:
            self._state.active_session = session_name
            self._save()
            return self._state.active_session

    def get_deployment(self, session_name: str) -> Optional[DeploymentRecord]:
        with self._lock:
            rec = self._state.deployments.get(session_name)
            return rec.model_copy(deep=True) if rec else None

    def list_deployments(self) -> Dict[str, DeploymentRecord]:
        with self._lock:
            return {k: v.model_copy(deep=True) for k, v in self._state.deployments.items()}

    def upsert_deployment(self, record: DeploymentRecord) -> DeploymentRecord:
        with self._lock:
            self._state.deployments[record.session_name] = record
            self._save()
            return record.model_copy(deep=True)

    def update_session_metadata(
        self,
        session_name: str,
        *,
        colab_url: Optional[str] = None,
        gpu_info: Optional[GpuInspectResult] = None,
        local_port: Optional[int] = None,
        remote_port: Optional[int] = None,
        verified_models: Optional[list[str]] = None,
    ) -> Optional[DeploymentRecord]:
        with self._lock:
            rec = self._state.deployments.get(session_name)
            if rec is None:
                return None
            if colab_url is not None:
                rec.colab_url = colab_url
            if gpu_info is not None:
                rec.gpu_info = gpu_info
            if local_port is not None:
                rec.local_port = local_port
            if remote_port is not None:
                rec.remote_port = remote_port
            if verified_models is not None:
                rec.last_verified_models = verified_models
            self._save()
            return rec.model_copy(deep=True)

    def remove_session(self, session_name: str) -> None:
        with self._lock:
            self._state.deployments.pop(session_name, None)
            self._state.adopted_sessions.pop(session_name, None)
            for k, v in list(self._state.adopted_sessions.items()):
                if isinstance(v, dict) and v.get("endpoint") == session_name:
                    self._state.adopted_sessions.pop(k, None)
            if self._state.active_session == session_name:
                self._state.active_session = None
            self._save()

    def record_adopted_session(
        self,
        *,
        session_name: str,
        endpoint: str,
        hardware: str = "",
        shape: str = "",
        variant: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            entry = {
                "name": session_name,
                "endpoint": endpoint,
                "hardware": hardware,
                "shape": shape,
                "variant": variant,
                "source": "web_adopted",
                "adopted_at": utc_now_iso(),
            }
            self._state.adopted_sessions[session_name] = entry
            self._save()
            return dict(entry)

    def list_adopted_sessions(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._state.adopted_sessions.items()}

    def get_favorite_presets(self) -> list[str]:
        with self._lock:
            return list(self._state.favorite_presets)

    def toggle_favorite_preset(self, preset_id: str) -> tuple[bool, list[str]]:
        """Toggle a preset ID in favorite_presets and persist immediately."""
        with self._lock:
            if preset_id in self._state.favorite_presets:
                self._state.favorite_presets = [
                    pid for pid in self._state.favorite_presets if pid != preset_id
                ]
                is_favorite = False
            else:
                self._state.favorite_presets.append(preset_id)
                is_favorite = True
            self._save()
            return is_favorite, list(self._state.favorite_presets)

    def get_notification_settings(self) -> NotificationSettings:
        with self._lock:
            return self._state.notifications.model_copy(deep=True)

    def update_notification_settings(
        self,
        *,
        notify_on_provision_success: Optional[bool] = None,
        notify_on_deploy_complete: Optional[bool] = None,
        notify_on_provision_failed: Optional[bool] = None,
    ) -> NotificationSettings:
        with self._lock:
            changed = False
            if notify_on_provision_success is not None:
                self._state.notifications.notify_on_provision_success = bool(notify_on_provision_success)
                changed = True
            if notify_on_deploy_complete is not None:
                self._state.notifications.notify_on_deploy_complete = bool(notify_on_deploy_complete)
                changed = True
            if notify_on_provision_failed is not None:
                self._state.notifications.notify_on_provision_failed = bool(notify_on_provision_failed)
                changed = True
            if changed:
                self._save()
            return self._state.notifications.model_copy(deep=True)

    def allocate_local_port(self, preferred: Optional[int] = None, exclude_ports: Optional[set[int]] = None) -> int:
        with self._lock:
            used = {d.local_port for d in self._state.deployments.values()}
            if exclude_ports:
                used |= exclude_ports

            if preferred and preferred not in used and _is_port_free(preferred):
                return preferred

            candidate = max(self._state.next_local_port, DEFAULT_TUNNEL_PORT_START)
            for _ in range(500):
                if candidate not in used and _is_port_free(candidate):
                    self._state.next_local_port = candidate + 1
                    if self._state.next_local_port > 28000:
                        self._state.next_local_port = DEFAULT_TUNNEL_PORT_START
                    self._save()
                    return candidate
                candidate += 1
            raise RuntimeError("Unable to find a free local port for SSH tunnel")
