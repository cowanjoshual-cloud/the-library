#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PORT="${LIBRARY_PORT:-8765}"
python3 -m uvicorn gui:app --host 127.0.0.1 --port "$PORT" &
SRV=$!
trap "kill $SRV 2>/dev/null" EXIT
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then break; fi
  sleep 0.5
done
xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true
wait $SRV
