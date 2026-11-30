#!/usr/bin/env bash
# Replay-only CI gate: no API key, dead upstream, WAL from the committed fixture.
# Passes only if every request hits, no permission violations, and the calibration gate passes.
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-replay-ci}"
FIXTURE="${FIXTURE:-services/workbench/fixtures/replay.wal}"

if [ ! -f "$FIXTURE" ]; then
  echo "missing $FIXTURE; run scripts/record.sh first" >&2
  exit 2
fi

# CI publishes these ports; stop the dev stack first.
for port in 5432 8787 8788; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port is in use; run 'docker compose down' for the dev stack first" >&2
    exit 2
  fi
done

# Shell env overrides .env. Compose needs the token even to run `down`.
export GEMINI_API_KEY=""
export REPLAY_ADMIN_TOKEN="${REPLAY_ADMIN_TOKEN:-$(openssl rand -hex 16)}"
export REPLAY_UPSTREAM_BASE="http://127.0.0.1:9"

cleanup() { docker compose -p "$PROJECT" down -v --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker compose -p "$PROJECT" build workbench
docker compose -p "$PROJECT" create replay-cache postgres
docker compose -p "$PROJECT" cp "$FIXTURE" replay-cache:/data/replay.wal
docker compose -p "$PROJECT" up -d --wait postgres replay-cache workbench
# exec, not run: compose v2.2.3 `run` drops output. The exit code is the gate.
docker compose -p "$PROJECT" exec -T workbench python -m workbench.cli ci
