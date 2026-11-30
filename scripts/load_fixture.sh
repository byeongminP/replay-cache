#!/usr/bin/env bash
# Load the committed fixture into the dev replay-cache so Eval and Playground run without an API key.
#   scripts/load_fixture.sh           empty cache only
#   scripts/load_fixture.sh --force   replace the WAL (old one kept as <wal>.bak)
set -euo pipefail
cd "$(dirname "$0")/.."

FIXTURE=services/workbench/fixtures/replay.wal
if [ ! -f "$FIXTURE" ]; then
  echo "missing $FIXTURE; run scripts/record.sh first" >&2
  exit 2
fi

docker compose up -d --wait replay-cache
wal_path=$(docker compose exec -T replay-cache printenv REPLAY_WAL_PATH 2>/dev/null | tr -d '[:space:]' || true)
wal_path=${wal_path:-/data/replay.wal}
wal_bytes=$(docker compose exec -T replay-cache python -c \
  "import os,sys;p=sys.argv[1];print(os.path.getsize(p) if os.path.exists(p) else 0)" "$wal_path" | tr -d '[:space:]')

if [ "$wal_bytes" != "0" ] && [ "${1:-}" != "--force" ]; then
  echo "the cache already holds $wal_bytes bytes of WAL; re-run with --force to replace it" >&2
  exit 1
fi
if [ "$wal_bytes" != "0" ]; then
  docker compose exec -T replay-cache cp "$wal_path" "$wal_path.bak"
  echo "kept the previous WAL as $wal_path.bak inside the cache volume"
fi

# Restart the cache even if the copy fails.
trap 'docker compose up -d replay-cache >/dev/null 2>&1 || true' EXIT
docker compose stop replay-cache
docker compose cp "$FIXTURE" "replay-cache:$wal_path"
docker compose up -d --wait replay-cache
trap - EXIT
echo "loaded $FIXTURE ($(wc -c < "$FIXTURE" | tr -d ' ') bytes); the cache restored it on start"

# A fixture recorded with a short TTL expires and starts returning 412.
short=$(docker compose exec -T replay-cache python - <<'PY'
import json, urllib.request
entries = json.load(urllib.request.urlopen("http://127.0.0.1:8787/__replay/lru", timeout=5))["entries"]
year_ms = 365 * 24 * 3600 * 1000
print(sum(1 for e in entries if e["ttl_remaining_ms"] < year_ms), len(entries))
PY
)
set -- $short
if [ "${1:-0}" != "0" ]; then
  echo "WARNING: $1 of $2 restored entries expire within a year and will stop serving replay requests; the fixture" >&2
  echo "         was not recorded with a long TTL. Re-record it with scripts/record.sh (needs GEMINI_API_KEY)." >&2
fi
