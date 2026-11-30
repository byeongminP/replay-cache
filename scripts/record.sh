#!/usr/bin/env bash
# Record the CI fixture live. Needs GEMINI_API_KEY in .env.
# Output: services/workbench/fixtures/replay.wal (committed).
# The WAL volume persists, so an interrupted run resumes. --fresh starts over.
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-replay-record}"
FIXTURE="${FIXTURE:-services/workbench/fixtures/replay.wal}"
FRESH=0
[ "${1:-}" = "--fresh" ] && FRESH=1

key=$(sed -n 's/^GEMINI_API_KEY=//p' .env | tail -n 1 | tr -d '[:space:]"')
if [ -z "$key" ]; then
  echo "GEMINI_API_KEY is empty in .env. Paste the key after the = sign, then re-run." >&2
  exit 1
fi

cleanup() { docker compose -p "$PROJECT" down --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT
if [ "$FRESH" = 1 ]; then docker compose -p "$PROJECT" down -v --remove-orphans >/dev/null 2>&1 || true; fi

# Long TTL so the fixture never expires.
export REPLAY_DEFAULT_TTL_S=3153600000
docker compose -p "$PROJECT" build workbench
docker compose -p "$PROJECT" up -d --wait postgres replay-cache workbench
# exec, not run: compose v2.2.3 `run` drops output.
docker compose -p "$PROJECT" exec -T workbench python -m workbench.cli record --workers 4

mkdir -p "$(dirname "$FIXTURE")"
docker compose -p "$PROJECT" cp replay-cache:/data/replay.wal "$FIXTURE"

# The key must never reach the WAL.
if LC_ALL=C grep -q -F -- "$key" "$FIXTURE"; then
  rm -f "$FIXTURE"
  echo "ABORT: the API key appears in the recorded WAL; fixture deleted." >&2
  exit 1
fi

echo "wrote $FIXTURE ($(wc -c < "$FIXTURE" | tr -d ' ') bytes); key not present in fixture."
