# replay-cache web

Static Next.js UI for running ReplayCache scenarios, querying the access-controlled RAG workbench, and comparing eval runs. Screenshots are in the [root README](../../README.md#screenshots).

## Quick start

Requires Node 22. The backends must be running; from the repo root, `docker compose up -d --wait postgres replay-cache workbench`.

```
npm install
npm run dev        # http://localhost:3000
npm run typecheck  # tsc --noEmit
npm test           # node --test lib/metrics.test.ts
npm run build      # static export to out/
```

`next dev` stands in for nginx through rewrites in `next.config.mjs`:

- `/__replay/*` and `/v1beta/*` go to `DEV_REPLAY_URL` (default `http://localhost:8787`).
- `/api/*` goes to `DEV_WORKBENCH_URL` (default `http://localhost:8788`).

Rewrites cannot add the admin token, so under `next dev` the buttons that change the cache (evict, load fixture, crash and recover) get 401. Use http://localhost:8080 for those.

The full stack serves this UI on http://localhost:8080 (`docker compose up -d --build --wait` from the repo root).

## Architecture

```
browser --> nginx :80 --+--> /                static export (out/)
   ^                    +--> /__replay/*      replay-cache:8787
   |                    +--> /v1beta/*        replay-cache:8787
   +-- polling          +--> /api/*           workbench:8788
```

nginx serves the export and proxies the three API prefixes, so the browser talks to one origin and neither backend needs CORS. Upstreams are resolved per request through Docker's DNS (`127.0.0.11`), so nginx starts and recovers while a backend is down.

`npm run build` produces `out/` (`output: "export"`, `trailingSlash: true`) and the image copies it into nginx. Assets under `/_next/static/` are cached as immutable; HTML is `no-cache`. The proxy read timeout is 70 s, matching the client timeout for generation calls.

- `app/page.tsx`: Scenarios page (`/`).
- `app/playground/`: Playground page.
- `app/eval/`: Eval page.
- `components/`: Nav (with live status), cache grid, banners, outcome chips, KPI tiles.
- `lib/api.ts`: all `fetch` calls; `lib/types.ts` mirrors the backend JSON.
- `lib/usePoll.ts`: polling hook; `lib/metrics.ts`, `lib/evalview.ts`: pure formatting and comparison logic (tested).
- `nginx.conf`, `proxy_common.conf`, `Dockerfile`: runtime image (node build stage, `nginx:1.27-alpine` runtime). The config is an nginx template: it adds `REPLAY_ADMIN_TOKEN` as a bearer token on `/__replay/{clear,crash,fixture}`, and refuses a POST there without an `X-Replay-Admin` header, so the browser never holds the token and other websites cannot trigger it. Anyone who can reach port 8080 can still send that header: this is a local dev guard, not user authentication. Bind the ports to `127.0.0.1` in `docker-compose.yml` if the machine is on a shared network.

## Features

**Scenarios (`/`).** Runs one of five scripted flows against the real gateway: cache hit, bypass, replay only, eight-way stampede, and crash and recover. Requests go to `POST /v1beta/models/{model}:generateContent` with an `x-replay-mode` header, and the outcome and key come back from `x-replay-cache` and `x-replay-key`. Stats and the LRU listing are polled every second from `/__replay/stats` and `/__replay/lru`. A cache grid colors each slot by remaining TTL, and TTLs read up to years. Under the scenario list, **Evict all entries** empties the cache (arm, then confirm) and **Load fixture** appears whenever recorded entries are missing, so you can run scenarios on a clean cache and restore Eval's data without leaving the page. They call `POST /__replay/clear` and `POST /__replay/fixture`.

**Crash and recover.** Stores an entry, asks for confirmation, then calls `POST /__replay/crash` and polls `/__replay/health` for up to 60 s. It then diffs the LRU listing before and after: entries restored, expiry times, order, WAL size, and observed downtime. The stampede scenario cross-checks its eight requests against `/__replay/requests`.

**Playground (`/playground/`).** Sends a question as a chosen tenant and role set to `POST /api/playground/query`, using the `baseline` or `candidate` retrieval variant in `replay` or `auto` mode. The answer shows citations and retrieved chunks. An access trace lists every document as visible or hidden, flags any retrieved or cited document outside the identity's view, and highlights the access-control lines of the ranking SQL. Golden cases from `/api/cases` prefill the form; tenants and roles come from `/api/meta`.

**Eval (`/eval/`).** Loads the latest result from `GET /api/eval/runs/latest` and starts a new one with `POST /api/eval/runs`. It shows case count, permission violations, eval time against the gate budget, and cache hits. A replay-miss notice offers **Load fixture and re-run**. Baseline and candidate are compared per metric with won/lost/tied bars, and per case with a filterable verdict table.

The nav bar polls `/__replay/stats` every 2 s on every page and shows online or unreachable with the WAL size. `usePoll` pauses while the tab is hidden and never overlaps requests.
