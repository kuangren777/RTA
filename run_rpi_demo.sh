#!/usr/bin/env bash
#
# One-command RPI demo: starts the RTA Defender sign-service, a mock upstream,
# and the new-api gateway (RPI signing on), then runs the tamper-detection matrix.
#
# Run from anywhere in Git Bash:   bash ./run_rpi_demo.sh
#
# Uses the mock upstream (no real LLM key needed). To test a real LLM instead,
# repoint new-api channel 1 (see RPI_TESTING notes) and the same chain applies.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ND="$ROOT/new-api"
DD="$ROOT/RTA Defender"

pids=()
cleanup() {
  echo
  echo "stopping services..."
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
  taskkill //F //IM new-api.exe >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

echo "[1/4] sign-service  -> :4600"
( cd "$DD" && py -m rta_defender.cli sign-service --port 4600 ) >"$DD/sign.log" 2>&1 &
pids+=($!)

echo "[2/4] mock upstream -> :4700"
( cd "$DD" && py -c "from rta_defender.crypto import generate_key_pair; from rta_defender.servers import start_mock_provider; import time; s=start_mock_provider(generate_key_pair(), port=4700); print(s.url); time.sleep(10**9)" ) >"$DD/mock.log" 2>&1 &
pids+=($!)

echo "[3/4] new-api       -> :3000 (RPI signing on)"
if [ ! -f "$ND/new-api.exe" ]; then
  echo "      building new-api.exe ..."
  ( cd "$ND" && go build -o new-api.exe . ) || { echo "go build failed"; exit 1; }
fi
( cd "$ND" && RPI_SIGN_ENABLED=true RPI_SIGN_URL=http://127.0.0.1:4600 ./new-api.exe --port 3000 --log-dir ./logs ) >"$ND/na.log" 2>&1 &
pids+=($!)

echo -n "      waiting for services"
for url in http://127.0.0.1:4600/rpi/pins http://127.0.0.1:4700/v1/models http://127.0.0.1:3000/api/setup; do
  until curl -s "$url" >/dev/null 2>&1; do echo -n "."; sleep 1; done
done
echo " up."
echo
echo "[4/4] tamper-detection matrix (agent -> shim -> relay -> new-api[sign] -> mock):"
echo
( cd "$DD" && py demo_newapi.py )
echo
echo "Services still running:  new-api :3000   sign-service :4600   mock :4700"
echo "Try a live request:"
echo "  TOKEN=sk-\$(py -c \"import sqlite3;print(sqlite3.connect(r'$ND/one-api.db').execute('select \\\"key\\\" from tokens limit 1').fetchone()[0])\")"
echo "  curl -s -D - http://127.0.0.1:3000/v1/chat/completions -H \"Authorization: Bearer \$TOKEN\" \\"
echo "    -H 'Content-Type: application/json' -H 'X-RPI-Session: me' -H 'X-RPI-Turn: 1' \\"
echo "    --data-binary '{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}'"
echo
echo "Press Ctrl+C to stop all services."
wait
