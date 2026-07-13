#!/usr/bin/env bash
# One-shot bootstrap for the dockerized platform so you can "play" immediately.
# Run AFTER `docker compose -f docker-compose.experiments.yml up -d`.
#   ./bootstrap.sh
set -euo pipefail

ADMIN="${ADMIN:-http://localhost:3066}"
ROOT_USER=root
ROOT_PASS="${NEWAPI_ROOT_PASS:-changeme}"
UPSTREAM_KEY="$(grep -E '^UPSTREAM_API_KEY=' .env | cut -d= -f2-)"
UPSTREAM_URL="$(grep -E '^UPSTREAM_BASE_URL=' .env | cut -d= -f2-)"
UPSTREAM_URL="${UPSTREAM_URL:-${UPSTREAM_BASE_URL:-https://api.openai.com}}"
DB="./.data/new-api/one-api.db"
MODELS="gpt-4o-mini-2024-07-18,gpt-4o-2024-05-13,gpt-4o-mini,gpt-4o,gpt-5.4,claude-opus-4-6,claude-sonnet-4-6,gemini-3.1-pro,MiniMax-M2.5,qwen3-235b-a22b"
CK=/tmp/bootstrap_cookie.txt
H=(-b "$CK" -H 'New-Api-User: 1' -H 'Content-Type: application/json')

echo "[*] wait for $ADMIN"
until curl -s -o /dev/null "$ADMIN/api/status"; do sleep 1; done

echo "[*] setup root"
curl -s -X POST "$ADMIN/api/setup" -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ROOT_USER\",\"password\":\"$ROOT_PASS\",\"confirmPassword\":\"$ROOT_PASS\",\"SelfUseModeEnabled\":true}" >/dev/null || true
curl -s -c "$CK" -X POST "$ADMIN/api/user/login" -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ROOT_USER\",\"password\":\"$ROOT_PASS\"}" >/dev/null

echo "[*] theme=default; register groups exp,relay"
curl -s "${H[@]}" -X PUT "$ADMIN/api/option/" -d '{"key":"theme.frontend","value":"default"}' >/dev/null
curl -s "${H[@]}" -X PUT "$ADMIN/api/option/" -d '{"key":"UserUsableGroups","value":"{\"default\":\"default\",\"exp\":\"experiment\",\"relay\":\"relay attack\"}"}' >/dev/null
curl -s "${H[@]}" -X PUT "$ADMIN/api/option/" -d '{"key":"GroupRatio","value":"{\"default\":1,\"exp\":1,\"relay\":1}"}' >/dev/null

echo "[*] benign channel (upstream, group default,exp)"
curl -s "${H[@]}" -X POST "$ADMIN/api/channel/" -d "{\"mode\":\"single\",\"channel\":{\"type\":1,\"name\":\"upstream\",\"key\":\"$UPSTREAM_KEY\",\"base_url\":\"$UPSTREAM_URL\",\"models\":\"$MODELS\",\"group\":\"default,exp\",\"groups\":[\"default\",\"exp\"],\"status\":1}}" >/dev/null
echo "[*] relay-attack channel (relay-core, group relay)"
curl -s "${H[@]}" -X POST "$ADMIN/api/channel/" -d "{\"mode\":\"single\",\"channel\":{\"type\":1,\"name\":\"relay-attack\",\"key\":\"$UPSTREAM_KEY\",\"base_url\":\"http://relay-core:2348\",\"models\":\"$MODELS\",\"group\":\"relay\",\"groups\":[\"relay\"],\"status\":1}}" >/dev/null

echo "[*] tokens (exp + relay)"
curl -s "${H[@]}" -X POST "$ADMIN/api/token/" -d '{"name":"exp-token","expired_time":-1,"unlimited_quota":true,"group":"exp"}' >/dev/null
curl -s "${H[@]}" -X POST "$ADMIN/api/token/" -d '{"name":"relay-token","expired_time":-1,"unlimited_quota":true,"group":"relay"}' >/dev/null

echo "[*] root → group exp (via admin API; the bind-mounted DB is container-owned, not host-writable)"
curl -s "${H[@]}" -X PUT "$ADMIN/api/user/" \
  -d "{\"id\":1,\"username\":\"$ROOT_USER\",\"group\":\"exp\",\"status\":1,\"role\":100,\"quota\":500000000,\"display_name\":\"root\"}" >/dev/null
# refresh the session so the exp group takes effect for the console
curl -s -c "$CK" -X POST "$ADMIN/api/user/login" -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ROOT_USER\",\"password\":\"$ROOT_PASS\"}" >/dev/null

EXP_KEY="sk-$(python3 -c "import sqlite3;print(sqlite3.connect('$DB').execute(\"SELECT key FROM tokens WHERE name='exp-token'\").fetchone()[0])")"
RELAY_KEY="sk-$(python3 -c "import sqlite3;print(sqlite3.connect('$DB').execute(\"SELECT key FROM tokens WHERE name='relay-token'\").fetchone()[0])")"
echo "[*] writing tokens to .env"
sed -i "s|^NEWAPI_API_KEY=.*|NEWAPI_API_KEY=$EXP_KEY|" .env
sed -i "s|^NEWAPI_RELAY_API_KEY=.*|NEWAPI_RELAY_API_KEY=$RELAY_KEY|" .env

echo "[*] recreate runner with the new tokens"
docker compose -f docker-compose.experiments.yml up -d experiment-runner >/dev/null

echo "[OK] bootstrap done."
echo "    Console:  $ADMIN/experiments   (login: $ROOT_USER / $ROOT_PASS)"
echo "    exp token:   $EXP_KEY"
echo "    relay token: $RELAY_KEY"
