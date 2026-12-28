#!/usr/bin/env bash
# Sends one image to the configured VLM and prints answer and duration.
# Usage: ./tests/vlm_test.sh image.jpg [model ...]
# Reads VLM_BASE_URL, VLM_API_KEY and VLM_MODEL from ../.env (relative to this script).
set -euo pipefail

ENV_FILE="$(cd "$(dirname "$0")/.." && pwd)/.env"
[ -f "$ENV_FILE" ] || { echo "Not found: $ENV_FILE" >&2; exit 1; }

read_env() {
  local value
  value=$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d '\r' \
    | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//; s/^"(.*)"$/\1/; s/^'\''(.*)'\''$/\1/') || true
  [ -n "$value" ] || { echo "$1 is missing or empty in $ENV_FILE" >&2; exit 1; }
  printf '%s' "$value"
}

[ $# -ge 1 ] || { echo "Usage: $0 image.jpg [model ...]" >&2; exit 1; }
IMAGE="$1"; shift
[ -f "$IMAGE" ] || { echo "Image not found: $IMAGE" >&2; exit 1; }

BASE=$(read_env VLM_BASE_URL)
KEY=$(read_env VLM_API_KEY)
if [ $# -eq 0 ]; then
  DEFAULT_MODEL=$(read_env VLM_MODEL)
  set -- "$DEFAULT_MODEL"
fi

MIME=$(file -b --mime-type "$IMAGE")
case "$MIME" in
  image/jpeg|image/png) ;;
  *) echo "Only JPEG and PNG are supported, got: $MIME" >&2; exit 1 ;;
esac

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PROMPT="List every gift box in this image with box color and ribbon color. Do not list furniture or trees."

for MODEL in "$@"; do
  echo "=== $MODEL"
  {
    printf '{"model":"%s","max_tokens":1000,"messages":[{"role":"user","content":[' "$MODEL"
    printf '{"type":"text","text":"%s"},' "$PROMPT"
    printf '{"type":"image_url","image_url":{"url":"data:%s;base64,' "$MIME"
    base64 < "$IMAGE" | tr -d '\n'
    printf '"}}]}]}'
  } > "$TMP/request.json"

  # The key is passed via stdin so that it does not appear in the process list.
  STATS=$(printf 'header = "Authorization: Bearer %s"\n' "$KEY" | curl -sS -K - \
    --max-time 120 -o "$TMP/response.json" -w '%{http_code} %{time_total}' \
    -H "Content-Type: application/json" -d @"$TMP/request.json" \
    "${BASE%/}/chat/completions") || { echo "Request failed"; continue; }

  python3 - "$TMP/response.json" <<'PY'
import json, sys
raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:
    print(json.loads(raw)["choices"][0]["message"]["content"])
except Exception:
    print(raw)
PY
  echo "HTTP ${STATS% *}, ${STATS#* } s"
  echo
done