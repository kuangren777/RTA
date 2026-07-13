#!/usr/bin/env bash
# Register an upstream channel on the the New API gateway.
#
# Usage:
#   ./setup_newapi_channel.sh --type 1 --name openai-upstream \
#       --key sk-UPSTREAM --models gpt-4o-mini,gpt-4o-2024-05-13 \
#       [--base-url https://api.openai.com] [--group default]
#
# Env overrides:
#   NEWAPI_ADMIN_URL  (default http://localhost:3002)
#   NEWAPI_ROOT_USER  (default root)
#   NEWAPI_ROOT_PASS  (default changeme)
#
# Channel types (common): 1=OpenAI  3=Azure  14=Anthropic  20=OpenAI-compatible
#   (full list: relay/channel + constant/ in the new-api repo)
set -euo pipefail

ADMIN_URL="${NEWAPI_ADMIN_URL:-http://localhost:3002}"
ROOT_USER="${NEWAPI_ROOT_USER:-root}"
ROOT_PASS="${NEWAPI_ROOT_PASS:-changeme}"

TYPE="" NAME="" KEY="" MODELS="" BASE_URL="" GROUP="default"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --type) TYPE="$2"; shift 2;;
    --name) NAME="$2"; shift 2;;
    --key) KEY="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --base-url) BASE_URL="$2"; shift 2;;
    --group) GROUP="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

[[ -z "$TYPE" || -z "$NAME" || -z "$KEY" || -z "$MODELS" ]] && {
  echo "required: --type --name --key --models" >&2; exit 2; }

COOKIE="$(mktemp)"
trap 'rm -f "$COOKIE"' EXIT

echo "[*] logging in to $ADMIN_URL as $ROOT_USER"
curl -s -c "$COOKIE" -X POST "$ADMIN_URL/api/user/login" \
  -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ROOT_USER\",\"password\":\"$ROOT_PASS\"}" >/dev/null

# Build JSON payload with python for safe escaping.
PAYLOAD="$(python3 - "$TYPE" "$NAME" "$KEY" "$MODELS" "$BASE_URL" "$GROUP" <<'PY'
import json, sys
t, name, key, models, base_url, group = sys.argv[1:7]
obj = {
    "type": int(t),
    "name": name,
    "key": key,
    "models": models,            # comma-separated list of served model names
    "group": group,
    "groups": [group],
    "status": 1,
}
if base_url:
    obj["base_url"] = base_url
print(json.dumps(obj))
PY
)"

echo "[*] creating channel '$NAME' (type=$TYPE, models=$MODELS)"
curl -s -b "$COOKIE" -H 'New-Api-User: 1' -H 'Content-Type: application/json' \
  -X POST "$ADMIN_URL/api/channel/" -d "$PAYLOAD"
echo
echo "[*] done. Verify with: curl -b cookie -H 'New-Api-User: 1' $ADMIN_URL/api/channel/?p=1&size=10"
