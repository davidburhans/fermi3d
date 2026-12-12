#!/usr/bin/env bash
# Start or stop the fermi3d webapp server (gallery + upload + job API).
#
# Runs under systemd --user so the server outlives the shell that started it; a plain
# backgrounded process gets reaped and the page stops responding.
#
# Usage:
#   showcase/serve.sh start [port]   # default 8899
#   showcase/serve.sh stop
#   showcase/serve.sh status
#   showcase/serve.sh logs
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT="fermi-showcase"
PYTHON="$ROOT/.venv/bin/python"
SERVER="$ROOT/showcase/serve.py"

cmd="${1:-start}"
port="${2:-8899}"

case "$cmd" in
  start)
    if [[ ! -x "$PYTHON" ]]; then
      echo "serve.sh: no virtualenv at $ROOT/.venv." >&2
      echo "  Run 'uv sync --extra dev' (or ./setup.sh) first, or start directly:" >&2
      echo "    uv run python -m fermi3d.webapp.server" >&2
      exit 1
    fi
    systemctl --user stop "$UNIT" 2>/dev/null || true
    sleep 1
    # cd to the repo root so the worker's relative paths (vendor/, weights/) resolve;
    # --repo-root is passed explicitly anyway so cwd never matters.
    cd "$ROOT"
    systemd-run --user --unit="$UNIT" --setenv=PATH="$PATH" \
      "$PYTHON" "$SERVER" --host 0.0.0.0 --port "$port" \
      --repo-root "$ROOT" --static-dir "$ROOT/showcase" >/dev/null
    sleep 3
    # Read the port back from the journal: serve.py falls through to the next free port
    # when the requested one is taken, so the unit name alone does not tell you where
    # it actually landed.
    actual="$(journalctl --user -u "$UNIT" -n 20 --no-pager 2>/dev/null \
      | grep -oE 'http://0\.0\.0\.0:[0-9]+' | tail -1 | grep -oE '[0-9]+$')"
    # hostname -I is not present on every distro, so read the address off `ip` instead
    # and fall back to loopback when nothing routable is found.
    lan="$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' \
      | cut -d/ -f1 | grep -v '^127' | head -1)"
    echo "showcase on port ${actual:-$port}"
    echo "  local — http://127.0.0.1:${actual:-$port}/"
    [ -n "$lan" ] && echo "  lan   — http://$lan:${actual:-$port}/"
    ;;
  stop)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    echo "stopped"
    ;;
  status)
    systemctl --user is-active "$UNIT" || true
    systemctl --user status "$UNIT" --no-pager | head -6
    ;;
  logs)
    journalctl --user -u "$UNIT" -f --no-pager
    ;;
  *)
    echo "usage: $0 {start [port]|stop|status|logs}" >&2
    exit 2
    ;;
esac