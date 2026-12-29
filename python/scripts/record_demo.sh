#!/bin/zsh
# Nested demo. The user controls the robot in the chat.
# Approval is manual. Every start builds a fresh nested environment.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

caffeinate -dims &
CAFFEINATE_PID=$!
cleanup() {
  if kill -0 "$CAFFEINATE_PID" 2>/dev/null; then
    kill "$CAFFEINATE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$ROOT/.venv/bin/python" "$ROOT/scripts/record_demo.py"
