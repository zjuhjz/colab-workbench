#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${HOST:-${COLAB_WORKBENCH_HOST:-0.0.0.0}}"
PORT="${PORT:-${COLAB_WORKBENCH_PORT:-8787}}"

echo "Starting Colab LLM Workbench (bind ${HOST}:${PORT})..."
echo "  Local URL:  http://127.0.0.1:${PORT}"

if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  if command -v ip >/dev/null 2>&1; then
    while IFS= read -r lan_ip; do
      [[ -n "$lan_ip" ]] && echo "  LAN URL:    http://${lan_ip}:${PORT}"
    done < <(
      ip -4 -o addr show up 2>/dev/null \
        | awk '{split($4, a, "/"); print a[1]}' \
        | awk '/^(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[0-1])\.)/ && !seen[$0]++'
    )
    while IFS= read -r vpn_ip; do
      [[ -n "$vpn_ip" ]] && echo "  VPN URL:    http://${vpn_ip}:${PORT}"
    done < <(
      ip -4 -o addr show up 2>/dev/null \
        | awk '{split($4, a, "/"); print a[1]}' \
        | awk '/^100\.(6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\./ && !seen[$0]++'
    )
  fi
fi

exec uv run colab-workbench --host "$HOST" --port "$PORT" "$@"
