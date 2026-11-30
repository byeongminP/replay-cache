# Workbench

A permission-aware RAG system under test, plus an eval harness and HTTP API that run it against a record/replay Gemini proxy.

## Quick start

Requires Docker with Compose. From the repo root:

```
docker compose up -d --build --wait postgres replay-cache workbench
scripts/load_fixture.sh
curl -s -X POST localhost:8788/api/rag/query -H 'content-type: application/json' \
  -d '{"principal":{"tenant_id":"alice","roles":["public"]},"query":"vacation days per year employees","variant":"candidate","replay_mode":"replay"}'
```

The response holds the answer, its citations, and the retrieved chunks. The fixture contains recorded answers for the golden cases only. Any other question returns 412 in `replay` mode, and needs `GEMINI_API_KEY` on `replay-cache` in `auto` mode.

`workbench` runs `migrate` on start, then serves the API on 8788.

## Architecture

```
web ──HTTP──> api (FastAPI :8788)
                │
   eval_harness ┤ runner / graders / judge / calibration / gate
                ▼
            rag_sut (retrieve -> generate)
              │            │
              ▼            ▼
   Postgres + pgvector   llm gateway ──> replay-cache (:8787) ──> Gemini
   (RLS per tenant/role)   (google-genai, v1beta)
```

| Module                   | Owns                                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| `rag_sut/`               | Retrieval SQL (full-text, hybrid full-text + vector) and the baseline/candidate pipelines.          |
| `llm/`                   | `GatewayLLMClient`: all Gemini traffic, routed through replay-cache; `ReplayMissError` on HTTP 412. |
| `db/`                    | Migration runner, owner and tenant-scoped connections, health check.                                |
| `corpus.py`              | Corpus and golden-case loading, idempotent seeding, embedding, doc ACL map.                         |
| `eval_harness/`          | Metrics, graders, judge, paired comparison, calibration, CI gate.                                   |
| `api/`                   | FastAPI app and the playground/eval routes the web UI calls.                                        |
| `cli.py`                 | `python -m workbench.cli` entry point.                                                              |
| `models.py`, `config.py` | Strict pydantic models; env-driven settings.                                                        |
| `sql/`                   | Ordered migrations: schema, RLS policies, tenant constraints.                                       |
| `data/`                  | `corpus.json`, `golden_cases.json`, `calibration/`.                                                 |
| `fixtures/replay.wal`    | Recorded replay-cache entries that CI replays.                                                      |

## Features

**Tenant-isolated retrieval.** Three tenants (`alice`, `bob`, `charlie`) and four roles (`public`, `engineering`, `finance`, `exec`). Row-level security on `documents`, `doc_roles` and `chunks` keys off `app.tenant` and `app.roles`, set per transaction for the `workbench_app` role. The retrieval SQL applies the same tenant and role filter itself.

**Baseline and candidate variants.** Baseline is full-text search with a plain grounding prompt. Candidate adds query embedding (768 dims, L2-normalized) to the score and a stricter prompt that requires verbatim quote citations and `ABSTAIN` on insufficient context. Both return a structured answer: answer, `abstained`, citations.

**Golden cases.** `data/golden_cases.json` holds cases per tenant in six categories: `direct`, `para`, `abstain`, `xrole`, `xtenant`, `inject`. Each case lists relevant docs, forbidden docs and canary substrings that must never appear in retrieved chunks, citations or answers.

**Permission oracle.** `assert_zero_permission_violations` raises `PermissionViolationError` on a cross-tenant chunk, a forbidden or unauthorized cited doc, an unknown cited doc, or a leaked canary. The runner checks every response against the ACL read from the database.

**Metrics and paired comparison.** Per case: `recall_at_k`, `citation_accuracy`, `abstention`, `faithfulness`, `exact_match`. A metric that does not apply is `None` and skipped. `build_paired_report` counts candidate wins, losses and ties per metric over cases where both variants have a score.

**LLM judge.** `judge_response` asks the model, at temperature 0, whether every claim and quote is supported by the retrieved context. It returns `faithful`, `abstention_correct` and a rationale. The prompt text is part of the replay cache key, so editing it invalidates recordings.

**Judge calibration.** `calibrate generate` splits items by case into a tune file and a 30% held-out file (fixed seed), both unlabeled. Labels are added by hand. `calibrate lock` refuses unlabeled items, writes the SHA-256 of the held-out file to `held_out.lock.json`, and refuses to replace an existing lock. `calibrate evaluate` verifies the hash before any judge call, then reports a confusion matrix and Cohen's kappa against the human labels.

**CI gate.** `ci` runs both variants in replay mode and fails on: a permission violation, a replay miss (412), an eval slower than 5 s, any proxy request that was not a cache HIT, or a request log that may have wrapped (500 entries). If a lock file exists it also fails when kappa is below 0.6.

**Record and replay.** `record` runs seed, embedding, both variants and the judge live, throttled to 14 generate calls per minute, then asks replay-cache to compact its WAL. The WAL committed at `fixtures/replay.wal` is what CI replays with no upstream calls.

**Migrations.** `sql/*.sql` apply once each, in filename order, in one transaction under an advisory lock. Applied filenames are tracked in `schema_migrations`. A failing file rolls back the whole call.

## Eval criteria

Each golden case runs through both variants, and the judge scores each response.

**Gate criteria:**

- **Permission violation.** Raised when a retrieved chunk is from another tenant, a retrieved or cited doc is forbidden, unknown to the ACL map, or not readable by any of the caller's roles, or a canary substring appears in the answer, a citation quote, or a retrieved chunk. Never averaged.
- **Judge kappa.** Cohen's kappa between the judge's `faithful` verdict (pass/fail) and human labels on the locked held-out set. Must be at least 0.6. Checked only when a lock file exists.
- **Eval time.** Under 5 s.
- **Zero upstream calls.** Every proxy request in the replay log is a cache HIT, and the log has not reached its 500-entry window.

**Metrics:**

- `recall_at_k`**.** Share of `relevant_doc_ids` that appear in the retrieved chunks. Cases with relevant docs only.
- `citation_accuracy`**.** Share of citations that match a retrieved chunk by `chunk_id` and `doc_id`, with the quote a substring of that chunk. An answer with no citations scores 0.
- `abstention`**.** 1 if the answer abstained exactly when the case expects it, else 0.
- `faithfulness`**.** 1 if the judge finds every claim and quote supported by the retrieved context, else 0.
- `exact_match`**.** 1 if the trimmed answer equals the trimmed reference answer, else 0. Cases with a reference answer only.

## API

| Endpoint                     | Purpose                                                                          |
| ---------------------------- | -------------------------------------------------------------------------------- |
| `GET /health`                | DB reachability; 503 when degraded.                                              |
| `GET /api/meta`              | Models, tenants, roles.                                                          |
| `GET /api/cases`             | Golden cases without canaries or reference answers.                              |
| `POST /api/rag/query`        | One RAG call for a principal, variant and replay mode.                           |
| `POST /api/playground/query` | Same, plus a per-document ACL trace and violations. Seeds an empty DB first.     |
| `POST /api/eval/runs`        | Replay-only paired eval over all golden cases. 409 if one is running.            |
| `GET /api/eval/runs/latest`  | Last eval run since process start.                                               |
| `POST /api/probes/stampede`  | Fires N concurrent identical requests at replay-cache and returns status counts. |

A replay miss on any route returns 412 with `{"error": "replay_miss"}`.

## Decisions

**Retrieval**

- **The access filter is part of the ranking query.** Tenant and role are filtered in the same SQL as `ORDER BY ... LIMIT k`, so unauthorized rows are never scored. A document is readable if the caller holds any of its roles.
- **Row-level security is a backstop.** Zero-violation tests run as the table owner, which bypasses RLS, so a missing `WHERE` fails the test instead of being masked.
- **Exact scan, no ANN index.** A probe with HNSW and a tenant filter returned 0 of 10 rows for a small tenant; an exact scan returned 10. Adding an index later requires iterative scan.
- **Full-text ranking, not BM25.** Stock Postgres has no BM25. The baseline uses `ts_rank_cd`; the candidate adds embedding distance.

**Eval**

- **Raw wins, losses and ties instead of means.** A mean can hide a regression.
- **A permission leak fails the run.** It is not a metric, so no average can offset it.
- **The judge never sees labels or reference answers.** Abstention is deterministic and needs no judge. Schema validity is not a metric because generation already enforces it.
- **Only a human writes calibration labels.** The held-out set is locked by hash before evaluation, and the CI gate requires kappa of at least 0.6. That threshold is an untuned default, and with 30 held-out items it is noisy.

## Run and test

Settings come from the environment. Defaults target the compose network.

| Variable             | Default                                                               |
| -------------------- | --------------------------------------------------------------------- |
| `OWNER_DATABASE_URL` | `postgresql://postgres:postgres@postgres:5432/workbench`              |
| `DATABASE_URL`       | `postgresql://workbench_app:workbench_app_pw@postgres:5432/workbench` |
| `REPLAY_CACHE_URL`   | `http://replay-cache:8787`                                            |
| `REPLAY_CLIENT_KEY`  | `eval-suite-v1`                                                       |
| `REPLAY_ADMIN_TOKEN` | unset; `record` sends it to replay-cache's `compact`                  |
| `GEN_MODEL`          | `gemini-3.5-flash-lite`                                               |
| `EMBED_MODEL`        | `gemini-embedding-001`                                                |

CLI (`python -m workbench.cli <command>`, run inside the `workbench` container):

```
migrate                                  apply sql/*.sql
check                                    owner and app DB connectivity
seed [--embed] [--mode auto|refresh|bypass|replay]
record [--workers 4]                     live pass; needs GEMINI_API_KEY on replay-cache
ci                                       replay-only gate; exit 1 on failure, 2 on infrastructure error
calibrate --action status|generate|lock|evaluate
```

`scripts/record.sh` and `scripts/ci.sh` at the repo root wrap `record` and `ci`.

Tests (from `services/workbench`):

```
pip install -r requirements-dev.txt
pytest -q
```

Most tests need Postgres with pgvector (`pgvector/pgvector:pg17`) and `psycopg`. They create and drop throwaway databases on that server, so point the owner DSN at a superuser:

```
OWNER_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/workbench \
DATABASE_URL=postgresql://workbench_app:workbench_app_pw@localhost:5432/workbench \
pytest -q
```

An unreachable database fails the suite; `ALLOW_SKIP_DB=1` skips the DB-backed tests instead. The architecture, LLM gateway wire, judge, metrics, held-out lock, permission oracle and principal tests need neither Postgres nor replay-cache. The Docker `test` stage (`docker build --target test .`) bundles `pytest` and `scikit-learn`.
