"""Configuration and local secrets store (.env) for Colab LLM Workbench."""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qsl, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STATE_FILE = DEFAULT_DATA_DIR / "state.json"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8787
DEFAULT_TUNNEL_PORT_START = 18000

_LOOPBACK_NET = ipaddress.IPv4Network("127.0.0.0/8")
_LINK_LOCAL_NET = ipaddress.IPv4Network("169.254.0.0/16")
_BENCHMARK_TUN_NET = ipaddress.IPv4Network("198.18.0.0/15")  # Clash / Mihomo Meta TUN range
_CGNAT_VPN_NET = ipaddress.IPv4Network("100.64.0.0/10")  # Tailscale / CGNAT VPN range
_RFC1918_NETS = (
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
)
_IP_ADDR_INET_RE = re.compile(r"\binet\s+(\d{1,3}(?:\.\d{1,3}){3})/\d+")


def resolve_bind_host() -> str:
    """Resolve server bind host (env HOST / COLAB_WORKBENCH_HOST override DEFAULT_HOST)."""
    for key in ("HOST", "COLAB_WORKBENCH_HOST"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return DEFAULT_HOST


def resolve_bind_port() -> int:
    """Resolve server bind port (env PORT / COLAB_WORKBENCH_PORT override DEFAULT_PORT)."""
    for key in ("PORT", "COLAB_WORKBENCH_PORT"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            try:
                port = int(raw)
                if 1 <= port <= 65535:
                    return port
            except ValueError:
                pass
    return DEFAULT_PORT


def _discover_host_ipv4_addresses() -> List[str]:
    """Collect candidate IPv4 addresses configured on active interfaces of this host."""
    found: List[str] = []

    # 1. Prefer `ip -4 -o addr show up` on Linux (lists all UP interfaces accurately even under TUN proxies)
    ip_bin = shutil.which("ip")
    if ip_bin:
        try:
            proc = subprocess.run(
                [ip_bin, "-4", "-o", "addr", "show", "up"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for match in _IP_ADDR_INET_RE.finditer(proc.stdout):
                    addr = match.group(1)
                    if addr not in found:
                        found.append(addr)
        except Exception:
            pass

    # 2. Fallback: hostname resolution
    if not found:
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                addr = info[4][0]
                if addr not in found:
                    found.append(addr)
        except OSError:
            pass

    # 3. Fallback: UDP route probes (no packets sent)
    if not found:
        for probe_target in (("192.168.0.1", 80), ("10.255.255.255", 1), ("8.8.8.8", 80)):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.connect(probe_target)
                    addr = sock.getsockname()[0]
                    if addr and addr not in found:
                        found.append(addr)
            except OSError:
                continue

    return found


def classify_ipv4_addresses(raw_ips: Iterable[str]) -> Dict[str, Any]:
    """Filter and prioritize candidate IPv4 addresses into LAN and VPN/Tailscale lists.

    - Prefers RFC1918 private LAN addresses (192.168.x.x, 10.x.x.x, 172.16-31.x.x).
    - Excludes loopback (127.0.0.0/8), link-local (169.254.0.0/16), and proxy/TUN
      benchmark ranges (198.18.0.0/15, e.g. Clash/Mihomo Meta 198.18.0.1).
    - Separates Tailscale / CGNAT addresses (100.64.0.0/10) into `vpn_ips`.
    """
    rfc1918_buckets: List[List[str]] = [[], [], []]
    other_lan_ips: List[str] = []
    vpn_ips: List[str] = []
    seen: set[str] = set()

    for raw in raw_ips:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            addr = ipaddress.IPv4Address(text)
        except ValueError:
            continue

        normalized = str(addr)
        if normalized in seen:
            continue
        seen.add(normalized)

        if (
            addr.is_unspecified
            or addr.is_multicast
            or addr.is_reserved
            or addr in _LOOPBACK_NET
            or addr in _LINK_LOCAL_NET
            or addr in _BENCHMARK_TUN_NET
        ):
            continue

        if addr in _CGNAT_VPN_NET:
            vpn_ips.append(normalized)
            continue

        matched_rfc1918 = False
        for idx, net in enumerate(_RFC1918_NETS):
            if addr in net:
                rfc1918_buckets[idx].append(normalized)
                matched_rfc1918 = True
                break
        if not matched_rfc1918:
            other_lan_ips.append(normalized)

    lan_ips = rfc1918_buckets[0] + rfc1918_buckets[1] + rfc1918_buckets[2] + other_lan_ips
    return {
        "lan_ips": lan_ips,
        "primary_lan_ip": lan_ips[0] if lan_ips else None,
        "vpn_ips": vpn_ips,
    }


def detect_network_addresses(raw_ips: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Detect and classify non-loopback IPv4 LAN and VPN (e.g. Tailscale) addresses."""
    candidates = list(raw_ips) if raw_ips is not None else _discover_host_ipv4_addresses()
    return classify_ipv4_addresses(candidates)


def build_network_info(
    *,
    bind_host: str,
    port: int,
    detected: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build structured network metadata for API responses and startup logs."""
    addrs = detected if detected is not None else detect_network_addresses()
    lan_ips: List[str] = list(addrs.get("lan_ips") or [])
    vpn_ips: List[str] = list(addrs.get("vpn_ips") or [])

    lan_urls = [f"http://{ip}:{port}" for ip in lan_ips]
    vpn_urls = [f"http://{ip}:{port}" for ip in vpn_ips]
    primary_lan_url = lan_urls[0] if lan_urls else None

    return {
        "bind_host": bind_host,
        "port": port,
        "lan_enabled": bind_host == "0.0.0.0",
        "local_url": f"http://127.0.0.1:{port}",
        "lan_urls": lan_urls,
        "primary_lan_url": primary_lan_url,
        "vpn_urls": vpn_urls,
    }


def resolve_colab_bin() -> str:
    """Resolve the `colab` CLI executable path."""
    override = os.environ.get("COLAB_BIN")
    if override:
        return override
    found = shutil.which("colab")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.exists():
        return str(fallback)
    return "colab"


def resolve_ssh_bin() -> str:
    """Resolve the local OpenSSH client path."""
    return os.environ.get("SSH_BIN") or shutil.which("ssh") or "ssh"


def mask_secret(value: Optional[str]) -> Optional[str]:
    """Return a masked preview of a secret without exposing its value."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) <= 8:
        return "*" * len(stripped)
    return f"{stripped[:4]}...{stripped[-4:]}"


def extract_wecom_webhook_key(url: Optional[str]) -> Optional[str]:
    """Extract the `key=` query parameter from a WeCom webhook URL, if present."""
    if not url:
        return None
    stripped = url.strip()
    if not stripped:
        return None
    try:
        parts = urlsplit(stripped)
        for k, v in parse_qsl(parts.query, keep_blank_values=False):
            if k.lower() == "key" and v.strip():
                return v.strip()
    except Exception:
        pass
    match = re.search(r"[?&]key=([^&\s]+)", stripped, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip() or None
    return None


def mask_wecom_webhook(value: Optional[str]) -> Optional[str]:
    """Return a masked WeCom webhook preview without exposing the secret key."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    key_val = extract_wecom_webhook_key(stripped)
    try:
        parts = urlsplit(stripped)
        origin = f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else ""
    except Exception:
        origin = ""
    if key_val:
        suffix = f"****{key_val[-4:]}" if len(key_val) >= 4 else "****"
        if origin:
            return f"{origin}/...key={suffix}"
        return f"...key={suffix}"
    if origin:
        tail = stripped[-4:] if len(stripped) > 8 else ""
        return f"{origin}/...****{tail}"
    return mask_secret(stripped)


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse a simple KEY=VALUE .env file."""
    result: Dict[str, str] = {}
    if not path.exists():
        return result
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def write_env_file(path: Path, values: Dict[str, str]) -> None:
    """Write a .env file atomically with 0600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Colab LLM Workbench local secrets & settings (gitignored)",
    ]
    for key in sorted(values):
        val = values[key]
        if val is None or val == "":
            continue
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'{key}="{escaped}"')
    content = "\n".join(lines) + "\n"

    tmp_path = path.with_suffix(".env.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(path)
    os.chmod(path, 0o600)


@dataclass
class SecretsManager:
    """Manages workbench-local secrets stored in .env (never reads ~/.hermes or ~/.config/colab-cli)."""

    env_file: Path = DEFAULT_ENV_FILE

    def _merged(self) -> Dict[str, str]:
        data = parse_env_file(self.env_file)
        for key in (
            "HF_TOKEN",
            "HF_ENDPOINT",
            "WORKBENCH_API_KEY",
            "COLAB_SSH_IDENTITY",
            "WECOM_WEBHOOK_URL",
        ):
            if key not in data and os.environ.get(key):
                data[key] = os.environ[key]
        return data

    def get(self, key: str) -> Optional[str]:
        val = self._merged().get(key)
        return val if val else None

    def get_hf_token(self) -> Optional[str]:
        return self.get("HF_TOKEN")

    def get_hf_endpoint(self) -> Optional[str]:
        return self.get("HF_ENDPOINT")

    def get_workbench_api_key(self) -> Optional[str]:
        return self.get("WORKBENCH_API_KEY")

    def get_ssh_identity(self) -> Optional[str]:
        return self.get("COLAB_SSH_IDENTITY")

    def get_wecom_webhook_url(self) -> Optional[str]:
        return self.get("WECOM_WEBHOOK_URL")

    def active_secret_values(self) -> list[str]:
        """Return secret strings that must always be redacted from logs."""
        secrets: list[str] = []
        for key in ("HF_TOKEN", "WORKBENCH_API_KEY", "WECOM_WEBHOOK_URL"):
            val = self.get(key)
            if val and len(val) >= 4:
                secrets.append(val)
                if key == "WECOM_WEBHOOK_URL":
                    key_param = extract_wecom_webhook_key(val)
                    if key_param and len(key_param) >= 4 and key_param not in secrets:
                        secrets.append(key_param)
        return secrets

    def update(
        self,
        *,
        hf_token: Optional[str] = None,
        clear_hf_token: bool = False,
        hf_endpoint: Optional[str] = None,
        workbench_api_key: Optional[str] = None,
        clear_workbench_api_key: bool = False,
        ssh_identity: Optional[str] = None,
        wecom_webhook_url: Optional[str] = None,
        clear_wecom_webhook_url: bool = False,
    ) -> None:
        current = parse_env_file(self.env_file)

        if clear_hf_token:
            current.pop("HF_TOKEN", None)
        elif hf_token is not None and hf_token.strip():
            current["HF_TOKEN"] = hf_token.strip()

        if hf_endpoint is not None:
            cleaned = hf_endpoint.strip().rstrip("/")
            if cleaned:
                current["HF_ENDPOINT"] = cleaned
            else:
                current.pop("HF_ENDPOINT", None)

        if clear_workbench_api_key:
            current.pop("WORKBENCH_API_KEY", None)
        elif workbench_api_key is not None and workbench_api_key.strip():
            current["WORKBENCH_API_KEY"] = workbench_api_key.strip()

        if ssh_identity is not None:
            cleaned_id = ssh_identity.strip()
            if cleaned_id:
                current["COLAB_SSH_IDENTITY"] = cleaned_id
            else:
                current.pop("COLAB_SSH_IDENTITY", None)

        if clear_wecom_webhook_url:
            current.pop("WECOM_WEBHOOK_URL", None)
        elif wecom_webhook_url is not None and wecom_webhook_url.strip():
            current["WECOM_WEBHOOK_URL"] = wecom_webhook_url.strip()

        write_env_file(self.env_file, current)

    def public_summary(self) -> Dict[str, object]:
        hf_tok = self.get_hf_token()
        api_key = self.get_workbench_api_key()
        wecom_url = self.get_wecom_webhook_url()
        return {
            "hf_token_configured": bool(hf_tok),
            "hf_token_preview": mask_secret(hf_tok),
            "hf_endpoint": self.get_hf_endpoint() or "",
            "workbench_api_key_configured": bool(api_key),
            "workbench_api_key_preview": mask_secret(api_key),
            "ssh_identity": self.get_ssh_identity() or "",
            "wecom_webhook_configured": bool(wecom_url),
            "wecom_webhook_masked": mask_wecom_webhook(wecom_url),
        }
