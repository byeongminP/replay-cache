# replay-cache

Caching proxy for the Gemini API, native and OpenAI-compatible. It stores upstream responses and can replay them with no upstream access. Python standard library only; no dependencies.

## Quick start

Requires Python 3.12.

```
REPLAY_WAL_PATH=./replay.wal python3 -m replay_cache
```

Nothing is recorded yet, so a request in `replay` mode misses without contacting Gemini:

```
curl -i -X POST localhost:8787/v1beta/models/gemini-3.5-flash-lite:generateContent \
  -H 'x-goog-api-key: demo' -H 'x-replay-mode: replay' -H 'content-type: application/json' \
  -d '{"contents":[{"parts":[{"text":"hi"}]}]}'
# HTTP/1.1 412, x-replay-cache: REPLAY_MISS
```

Drop the `x-replay-mode` header and set `GEMINI_API_KEY` to fetch from Gemini and store the response.

Tests need only `pytest`: `python3 -m pytest -q`.

Docker:

```
docker build --target runtime -t replay-cache .
docker run -p 8787:8787 -v replay-data:/data replay-cache
```

## Architecture

```
client -> server (ThreadingHTTPServer)
            |-- /__replay/*  -> control
            '-- everything else -> gateway -> routing -> engine --hit--> response
                                                            |
                                                            |-- LRU + TTL (memory)
                                                            |-- WAL (disk, crash recovery)
                                                            '--miss--> upstream -> Gemini API
```

| Module                               | Owns                                                                           |
| ------------------------------------ | ------------------------------------------------------------------------------ |
| `server.py`                          | HTTP/1.1 handler, body reading, response writing, control vs. gateway dispatch |
| `gateway.py`                         | Replay modes, request validation, upstream headers, request logging            |
| `routing.py`                         | Client path to upstream URL mapping, streaming detection                       |
| `keys.py`                            | Cache key derivation                                                           |
| `engine.py`                          | LRU, TTL, single-flight loading, WAL appends, recovery, compaction, stats      |
| `lru.py`                             | Hash map plus hand-written doubly linked list; not thread-safe                 |
| `wal.py`, `records.py`               | Framed append-only log; PUT/TOUCH/DEL record encoding                          |
| `upstream.py`                        | `http.client` forwarding, buffered and streaming                               |
| `control.py`                         | `/__replay/*` endpoints and the admin-token check                              |
| `fixture.py`                         | Read-only reader for the recorded WAL that `POST /__replay/fixture` loads      |
| `request_log.py`                     | Bounded in-memory log of recent requests                                       |
| `config.py`, `app.py`, `__main__.py` | Env config, wiring, process entry and signal handling                          |

## Features

**Routing.** `/v1beta/...` is forwarded unchanged. `/v1/chat/completions` and `/v1/embeddings` map to `/v1beta/openai/...` with the query preserved. Other paths return 404 `unroutable_path`.

**Credentials.** The client sends `Authorization: Bearer <key>` or `x-goog-api-key`; a request with neither gets 401. If `GEMINI_API_KEY` is set, it replaces the client key on the upstream call. The client key still scopes the cache key.

**Replay modes.** The `x-replay-mode` header selects one; the default is `auto`.

- `auto`: serve from cache, otherwise fetch upstream and store.
- `refresh`: always fetch upstream and overwrite the entry.
- `bypass`: fetch upstream, never read or write the cache.
- `replay`: serve from cache only. A miss returns 412 `replay_miss` and does not touch the upstream, LRU order, or WAL.

An unknown mode returns 400. Responses carry `x-replay-cache` (`HIT`, `MISS`, `COALESCED`, `REFRESH`, `BYPASS`, `REPLAY_MISS`) and, when a key exists, `x-replay-key`.

**Cache keying.** The key is a SHA-256 over canonical JSON of the hashed API key, the path with query, and the body. Top-level `user`, `metadata`, `store` and `stream_options` are dropped from the body; nested fields of those names are kept. Empty and non-JSON bodies are keyed by their raw hash. Only POST requests are cached. Streaming requests (`:streamGenerateContent`, `alt=sse`, or `"stream": true`) and non-POST requests are never cached; they are relayed upstream, or return `replay_miss` in `replay` mode.

**LRU and TTL.** Capacity is a hard entry count, and the least recently used entry is evicted first. Entries expire after `REPLAY_DEFAULT_TTL_S`, or per request with `x-replay-ttl` (positive integer seconds, else 400). Only status-200 responses are stored.

**Single-flight.** Concurrent misses for one key share a single upstream call and report `COALESCED`. An upstream error reaches every waiter and nothing is stored.

**Write-ahead log.** Each store, delete and hit is appended before it is applied in memory. Frames are `[len u32][crc32 u32][payload]` with JSON payloads. Stores and deletes are fsynced; hit records are only flushed to the OS.

**Crash recovery.** Startup replays the log into a fresh LRU, which restores entries, recency order and remaining TTLs. Expired entries are dropped. A torn tail is truncated. Corruption in the middle of the log raises `WALCorruptionError` and startup fails, leaving the file untouched. A JSON recovery report is printed at startup.

**Compaction.** `POST /__replay/compact` rewrites the log as one PUT per live entry through a temp file and an atomic rename.

**Request log.** Every gateway request is recorded with method, path (no query), mode, outcome, status, key and latency. The log holds the last 500 entries. Outcomes add `REJECTED` (validation failures) and `ERROR` (upstream 502, internal 500) to the cache labels above.

## Control plane

Endpoints live under `/__replay/`. Other paths return 404 and wrong methods 405. Every non-GET endpoint needs `Authorization: Bearer $REPLAY_ADMIN_TOKEN`: a missing or wrong token is 401, and with no token configured they all return 403 `admin_disabled`. GET endpoints are open. In compose, the web container's nginx adds the token for the UI and requires an `X-Replay-Admin` header on those POSTs. Port 8787 and the web port are published on all interfaces; whoever can reach the web port can use the UI path, so bind them to `127.0.0.1` on a shared network.

| Endpoint   | Method | Returns                                                                              |
| ---------- | ------ | ------------------------------------------------------------------------------------ |
| `health`   | GET    | `{"status":"ok"}`                                                                    |
| `stats`    | GET    | size, capacity, hits, misses, coalesced, evictions, expirations, inflight, WAL bytes |
| `lru`      | GET    | Entries, most recent first, with TTL remaining and body size                         |
| `requests` | GET    | Recent requests, newest first; optional `?limit=N`                                   |
| `compact`  | POST   | Bytes before/after, entries written                                                  |
| `clear`    | POST   | `{"evicted":N}`; removes every entry and empties the log                             |
| `crash`    | POST   | 202, then SIGKILL after 100 ms; 403 unless `REPLAY_ALLOW_CRASH=1`                    |
| `fixture`  | GET    | `{"configured","available","present"}`: fixture entries, and how many the cache holds |
| `fixture`  | POST   | `{"loaded":N}`; replaces the cache with the fixture and rewrites the log; 409 `fixture_not_configured`, `fixture_missing` or `fixture_unreadable` |

## Configuration

Non-integer values for the numeric variables fail at startup.

| Variable               | Default                                     |
| ---------------------- | ------------------------------------------- |
| `REPLAY_HOST`          | `0.0.0.0`                                   |
| `REPLAY_PORT`          | `8787`                                      |
| `REPLAY_WAL_PATH`      | `/data/replay.wal`                          |
| `REPLAY_CAPACITY`      | `1024`                                      |
| `REPLAY_DEFAULT_TTL_S` | `3600`                                      |
| `REPLAY_UPSTREAM_BASE` | `https://generativelanguage.googleapis.com` |
| `GEMINI_API_KEY`       | unset; replaces the client key upstream     |
| `REPLAY_ALLOW_CRASH`   | unset; `1` enables `POST /__replay/crash`   |
| `REPLAY_ADMIN_TOKEN`   | unset; required for every non-GET endpoint  |
| `REPLAY_FIXTURE_PATH`  | unset; WAL that `POST /__replay/fixture` loads (opened read-only) |

## Decisions

- **Clients pin `v1beta`.** `google-genai` defaults to `/v1`, which collides with the OpenAI-compatible `/v1/*` paths.
- **One lock; the upstream call runs outside it.** Hits never wait on the network.
- **fsync on store and delete, not on hits.** Hits never wait on disk. After power loss, recency order can roll back; entries and TTLs are kept. A `kill -9` loses nothing, because hit records still reach the OS.
- **Only an incomplete last frame is truncated.** Truncating mid-file corruption would silently drop good entries.
- **Known limit.** Thread per connection and weak timeouts: a demonstration, not production-grade.
