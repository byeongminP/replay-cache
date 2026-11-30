# Replay Cache

A caching proxy for the Gemini API that records responses and replays them offline, plus a permission-aware RAG app and eval harness built on it. Once responses are recorded, eval and CI make no model calls.

<p align="center">
  <img src="docs/lru-cache.svg" alt="replay-cache LRU cache in front of the Gemini model" width="608">
</p>

| Service                                 | Port | Role                                                                                                     |
| --------------------------------------- | ---- | -------------------------------------------------------------------------------------------------------- |
| [`replay-cache`](services/replay-cache) | 8787 | Caching proxy: LRU with TTL, write-ahead log, crash recovery, replay mode. Python standard library only. |
| [`workbench`](services/workbench)       | 8788 | Three-tenant RAG over Postgres with row-level security, golden-case evals, judge calibration, CI gate.   |
| [`web`](services/web)                   | 8080 | UI for scenarios, an access-trace playground, and eval comparison.                                       |
| Postgres (pgvector)                     | 5432 | Documents, chunks, and per-tenant access rules.                                                          |

## Developer setup

Requires Docker with Compose. Python 3.12 and Node 22 are needed only to run tests outside containers.

```
cp .env.example .env         # set REPLAY_ADMIN_TOKEN (openssl rand -hex 24); compose refuses to start without it
docker compose up -d --build --wait
scripts/load_fixture.sh
```

Open http://localhost:8080. The fixture preloads recorded responses, so Playground and Eval work without an API key. After you evict the cache on the Scenarios page, **Load fixture** (same panel) puts it back; the Eval and Playground replay-miss notices have the same button. To run the eval from the shell:

```
curl -s -X POST localhost:8788/api/eval/runs
```

`load_fixture.sh` refuses to replace a cache that already holds data; add `--force` to overwrite it.

Scenarios other than Replay only call Gemini and need a Google AI Studio key:

```
# set GEMINI_API_KEY in .env, then:
docker compose up -d
```

| Task                  | Command                                                                      |
| --------------------- | ---------------------------------------------------------------------------- |
| Replay-only CI gate   | `scripts/ci.sh`                                                              |
| Re-record the fixture | `scripts/record.sh` (needs `GEMINI_API_KEY`)                                 |
| `replay-cache` tests  | `cd services/replay-cache && python3 -m pytest -q`                           |
| `web` tests           | `cd services/web && npm install && npm test`                                 |
| `workbench` tests     | See [its README](services/workbench/README.md#run-and-test) (needs Postgres) |

## Architecture

![Architecture](docs/architecture.png)

Source: [`docs/architecture.mmd`](docs/architecture.mmd). Re-render with `npx @mermaid-js/mermaid-cli -i docs/architecture.mmd -o docs/architecture.png -s 2 -w 1400`.

## Screenshots

**Scenarios.** Scripted cache flows against the live gateway.

![Scenarios](docs/scenarios.png)

**Playground.** Ask as a tenant and role set; see which documents were visible, retrieved, and cited.

![Playground](docs/playground.png)

**Eval.** Candidate against baseline on 42 golden cases, served entirely from recorded responses.

![Eval](docs/eval.png)

## Key decisions

- `replay-cache` **is its own stdlib-only process.** The crash demo (`POST /__replay/crash`) kills the process itself, so the UI survives. Mounting `docker.sock` into `workbench` would grant host-level Docker control.
- **Secretless CI.** Clients send a logical key (`eval-suite-v1`). The cache hashes that key, and the real `GEMINI_API_KEY` is swapped in only on upstream calls, so a recorded WAL replays with no secrets.
- **The committed WAL is the CI contract.** Changing any prompt by one character misses the cache, returns 412, and fails the build. A mocked LLM would not exercise the proxy.
- **No LLM frameworks.** They hide the exact prompt bytes that the cache key depends on.
