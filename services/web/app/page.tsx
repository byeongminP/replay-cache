"use client";
import { useEffect, useState } from "react";
import { Unreachable } from "../components/Banner.tsx";
import { CacheGrid } from "../components/CacheGrid.tsx";
import { fixtureFailure } from "../components/FixtureAction.tsx";
import { OutcomeChip } from "../components/OutcomeChip.tsx";
import {
  clearCache,
  crash,
  generate,
  getFixture,
  getLru,
  getRequests,
  getStats,
  isHealthy,
  loadFixture,
  reasonOf,
} from "../lib/api.ts";
import type { GenerateResult } from "../lib/api.ts";
import {
  diffRecovery,
  fmtBytes,
  fmtMs,
  fmtTtl,
  newestFirst,
} from "../lib/metrics.ts";
import type { RecoveryDiff } from "../lib/metrics.ts";
import type { LruEntry, ReplayMode } from "../lib/types.ts";
import { genModelOf, useMeta } from "../lib/useMeta.ts";
import { useArm } from "../lib/useArm.ts";
import { usePoll } from "../lib/usePoll.ts";

const SCENARIOS = [
  {
    id: "warm",
    name: "Cache hit",
    short: "Fill a new entry, then serve it.",
    detail: "Send the same request twice, resulting in a cache hit.",
  },
  {
    id: "bypass",
    name: "Bypass cache",
    short: "Forward both requests.",
    detail: "Send two requests without reading or writing the cache.",
  },
  {
    id: "replay",
    name: "Replay only",
    short: "Use saved answers only.",
    detail: "Try a saved request and a new one. Neither can call the model.",
  },
  {
    id: "stampede",
    name: "Stampede",
    short: "Send eight at once.",
    detail:
      "Send eight identical requests together. Watch which one loads and which ones wait.",
  },
  {
    id: "recovery",
    name: "Crash & recover",
    short: "Restore entries from disk.",
    detail:
      "Store an entry, stop the cache process, and compare it after restart.",
  },
] as const;
type Scenario = (typeof SCENARIOS)[number]["id"];
type RequestState = "queued" | "pending" | "done" | "failed" | "skipped";
interface RunRequest {
  id: number;
  label: string;
  state: RequestState;
  status?: number;
  outcome?: string | null;
  latencyMs?: number;
  key?: string | null;
  text?: string | null;
}
interface RecoveryResult {
  diff: RecoveryDiff;
  before: LruEntry[];
  after: LruEntry[];
  downMs: number | null;
  walBefore: number;
  walAfter: number;
}

const BASE_PROMPT = "In one sentence, what is a write-ahead log?";

export default function Scenarios() {
  const stats = usePoll(getStats);
  const lru = usePoll(getLru);
  const fixture = usePoll(getFixture);
  const model = genModelOf(useMeta());
  const [scenario, setScenario] = useState<Scenario>("warm");
  const [requests, setRequests] = useState<RunRequest[]>([]);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState("Ready to run");
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [replayPrompt, setReplayPrompt] = useState<string | null>(null);
  const [warmKey, setWarmKey] = useState<string | null>(null);
  const [confirmCrash, setConfirmCrash] = useState(false);
  const [recovery, setRecovery] = useState<RecoveryResult | null>(null);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [working, setWorking] = useState<"evict" | "load" | null>(null);
  const [evicted, setEvicted] = useState<number | null>(null);
  const evictArm = useArm();
  const loadArm = useArm();
  const size = stats.data?.size ?? 0;
  // A fixture bigger than the cache can never be fully present, so compare against what fits.
  const missingFixture =
    fixture.data !== null &&
    fixture.data.configured &&
    fixture.data.present < Math.min(fixture.data.available, stats.data?.capacity ?? Infinity);

  useEffect(() => {
    if (evicted === null) return;
    const timer = setTimeout(() => setEvicted(null), 3000);
    return () => clearTimeout(timer);
  }, [evicted]);

  /** Both actions replace the cache contents: runtime entries and any selection go with them. */
  async function changeCache(kind: "evict" | "load") {
    setWorking(kind);
    try {
      if (kind === "evict") setEvicted((await clearCache()).evicted);
      else await loadFixture();
      setSelectedKey(null);
      setReplayPrompt(null);
    } catch (e) {
      setError(kind === "evict" ? `Could not evict entries: ${reasonOf(e)}` : fixtureFailure(e));
    } finally {
      setWorking(null);
    }
  }

  const cacheLocked = busy || confirmCrash || working !== null;
  const evictAll = () => {
    if (!cacheLocked && evictArm.press()) void changeCache("evict");
  };
  // An empty cache has nothing to lose, so loading needs no confirmation.
  const loadFromFixture = () => {
    if (!cacheLocked && (size === 0 || loadArm.press())) void changeCache("load");
  };

  const current = SCENARIOS.find((item) => item.id === scenario)!;
  const entries = newestFirst(lru.data ?? []);
  const lastKey = requests.findLast((r) => r.key)?.key;
  const activeKey = selectedKey ?? lastKey;
  const selectedEntry = entries.find((entry) => entry.key === activeKey);
  const shownEntries = entries.slice(0, 6);
  if (
    selectedEntry &&
    !shownEntries.some((entry) => entry.key === selectedEntry.key)
  )
    shownEntries.push(selectedEntry);

  const totals = {
    HIT: 0,
    MISS: 0,
    COALESCED: 0,
    forwarded: 0,
    non200: 0,
    noResponse: 0,
  };
  for (const request of requests) {
    if (
      request.outcome === "HIT" ||
      request.outcome === "MISS" ||
      request.outcome === "COALESCED"
    ) {
      totals[request.outcome] += 1;
    }
    if (
      request.outcome === "MISS" ||
      request.outcome === "BYPASS" ||
      request.outcome === "REFRESH"
    )
      totals.forwarded += 1;
    if (request.status !== undefined && request.status !== 200)
      totals.non200 += 1;
    if (request.state === "failed") totals.noResponse += 1;
  }

  function choose(next: Scenario) {
    if (busy || next === scenario) return;
    setScenario(next);
    setRequests([]);
    setStage("Ready to run");
    setError(null);
    setNote(null);
    setRecovery(null);
    setConfirmCrash(false);
    setWarmKey(null);
    setSelectedKey(null);
  }

  function updateRequest(id: number, fields: Partial<RunRequest>) {
    setRequests((rows) =>
      rows.map((row) => (row.id === id ? { ...row, ...fields } : row)),
    );
  }

  async function send(
    id: number,
    prompt: string,
    mode: ReplayMode,
  ): Promise<GenerateResult> {
    updateRequest(id, { state: "pending" });
    try {
      const result = await generate({ prompt, model, mode });
      updateRequest(id, {
        state: "done",
        status: result.status,
        outcome: result.outcome,
        latencyMs: result.latencyMs,
        key: result.key,
        text: result.text,
      });
      if (result.key) setSelectedKey(result.key);
      return result;
    } catch (cause) {
      updateRequest(id, { state: "failed" });
      throw cause;
    }
  }

  async function sendTogether(
    labels: string[],
    prompt: string,
    mode: ReplayMode,
  ) {
    setRequests(labels.map((label, id) => ({ id, label, state: "pending" })));
    const settled = await Promise.allSettled(
      labels.map((_, id) => send(id, prompt, mode)),
    );
    const completed: GenerateResult[] = [];
    let failures = 0;
    let non200 = 0;
    for (const result of settled) {
      if (result.status === "rejected") failures += 1;
      else {
        completed.push(result.value);
        if (result.value.status !== 200) non200 += 1;
      }
    }
    if (failures > 0)
      setError(
        `${failures} requests got no response. Check the gateway and upstream.`,
      );
    if (non200 > 0)
      setNote(
        `${non200} requests returned a non-200 response. Check the gateway or upstream before retrying.`,
      );
    return completed;
  }

  async function runScenario() {
    if (busy || confirmCrash || working !== null) return;
    setBusy(true);
    setRequests([]);
    setError(null);
    setNote(null);
    setRecovery(null);
    setSelectedKey(null);
    setStage("Sending requests…");
    try {
      if (scenario === "warm") {
        const prompt = `${BASE_PROMPT} [run ${crypto.randomUUID()}]`;
        setRequests([
          { id: 0, label: "New request", state: "queued" },
          { id: 1, label: "Same request again", state: "queued" },
        ]);
        const first = await send(0, prompt, "auto");
        if (first.status !== 200) {
          updateRequest(1, { state: "skipped" });
          setNote(
            "The first request was not saved. The second was skipped; check the upstream response.",
          );
        } else {
          const second = await send(1, prompt, "auto");
          if (second.status === 200) setReplayPrompt(prompt);
        }
      } else if (scenario === "bypass") {
        await sendTogether(
          ["Request 1", "Request 2"],
          replayPrompt ?? BASE_PROMPT,
          "bypass",
        );
      } else if (scenario === "replay") {
        setRequests([
          { id: 0, label: "Previously used request", state: "queued" },
          { id: 1, label: "New request", state: "queued" },
        ]);
        if (!replayPrompt)
          setNote(
            "Run “Cache hit” to save an answer first. Without it, both requests may miss.",
          );
        await send(0, replayPrompt ?? BASE_PROMPT, "replay");
        await send(
          1,
          `${BASE_PROMPT} [unseen ${crypto.randomUUID()}]`,
          "replay",
        );
      } else if (scenario === "stampede") {
        const results = await sendTogether(
          Array.from({ length: 8 }, (_, id) => `Request ${id + 1}`),
          `In one sentence, explain a cache stampede. [run ${crypto.randomUUID()}]`,
          "auto",
        );
        const key = results.find((result) => result.key)?.key;
        try {
          const log = await getRequests(500);
          const matched = key
            ? log.filter((entry) => entry.key === key && entry.mode === "auto")
            : [];
          const logCounts: Record<string, number> = {};
          for (const entry of matched)
            logCounts[entry.outcome] = (logCounts[entry.outcome] ?? 0) + 1;
          const outcomes = Object.entries(logCounts)
            .map(([outcome, n]) => `${n} ${outcome}`)
            .join(", ");
          setNote(
            matched.length === 8 && results.length === 8
              ? `Eight gateway-log records matched this run: ${outcomes}. Cards show individual response headers.`
              : `${matched.length} of 8 gateway-log records matched${outcomes ? `: ${outcomes}` : ""}. Cards show direct responses; failures without keys or log rollover cannot be attributed.`,
          );
        } catch {
          setNote(
            "Requests finished, but the gateway log could not be checked. Cards show direct responses or failures.",
          );
        }
      } else {
        const prompt = `Name one prime number. [recovery ${crypto.randomUUID()}]`;
        setRequests([{ id: 0, label: "Store an entry", state: "queued" }]);
        const result = await send(0, prompt, "auto");
        if (result.status !== 200 || !result.key)
          throw new Error(
            "The entry was not stored. Check the upstream response before trying again.",
          );
        const before = await getLru();
        if (!before.some((entry) => entry.key === result.key))
          throw new Error(
            "The entry is not in cache. The process was not stopped.",
          );
        setWarmKey(result.key);
        setConfirmCrash(true);
        setStage("Entry saved · awaiting confirmation");
        setNote(
          "The next step stops the cache process. In-flight requests may fail.",
        );
        return;
      }
      setStage("Run finished");
    } catch (cause) {
      setRequests((rows) =>
        rows.map((row) =>
          row.state === "queued" ? { ...row, state: "skipped" } : row,
        ),
      );
      setError(
        `${cause instanceof Error ? cause.message : String(cause)} Check the gateway and upstream, then retry.`,
      );
      setStage("Run stopped");
    } finally {
      setBusy(false);
    }
  }

  async function confirmRecovery() {
    if (busy || !confirmCrash || !warmKey) return;
    setBusy(true);
    setConfirmCrash(false);
    setError(null);
    try {
      const [before, s0] = await Promise.all([getLru(), getStats()]);
      if (!before.some((entry) => entry.key === warmKey))
        throw new Error(
          "The entry expired before the restart. No process was stopped.",
        );
      setStage("Stopping cache process…");
      const status = await crash();
      if (status === 403)
        throw new Error("Crash recovery is disabled on this gateway.");
      if (status !== 202)
        throw new Error(
          `The gateway returned HTTP ${status}; it may not have stopped.`,
        );
      setStage("Waiting for the cache to restart…");
      let downAt: number | null = null;
      let upAt: number | null = null;
      const startedWaiting = performance.now();
      const deadline = startedWaiting + 60_000;
      while (performance.now() < deadline) {
        const healthy = await isHealthy(800);
        if (!healthy && downAt === null) downAt = performance.now();
        if (
          healthy &&
          (downAt !== null || performance.now() - startedWaiting > 2000)
        ) {
          upAt = performance.now();
          break;
        }
        const { promise, resolve } = Promise.withResolvers<void>();
        setTimeout(resolve, 100);
        await promise;
      }
      if (upAt === null)
        throw new Error(
          "The cache did not become healthy within 60 seconds. Check docker compose ps.",
        );
      const [after, s1] = await Promise.all([getLru(), getStats()]);
      const diff = diffRecovery(before, after);
      setRecovery({
        diff,
        before,
        after,
        downMs: downAt === null ? null : upAt - downAt,
        walBefore: s0.wal_bytes,
        walAfter: s1.wal_bytes,
      });
      setStage(
        downAt === null
          ? "Comparison complete · restart unverified"
          : "Recovery compared",
      );
      setNote(
        downAt === null
          ? "The outage was not observed. Entries were compared, but the restart is unverified."
          : diff.lost === 0 && diff.expiriesIdentical
            ? "Entries and expiry times survived the restart. Process counters start over."
            : "Some entries or expiry times changed. Check the recovery details below.",
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
      setStage("Recovery stopped");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="scenario-shell">
      <aside className="scenario-rail" aria-label="Scenario selection">
        <h2>Scenarios</h2>
        <div
          role="tablist"
          aria-label="Choose a scenario"
          aria-orientation="vertical"
        >
          {SCENARIOS.map((item, index) => (
            <button
              type="button"
              role="tab"
              id={`tab-${item.id}`}
              key={item.id}
              aria-selected={scenario === item.id}
              aria-controls="scenario-content"
              tabIndex={scenario === item.id ? 0 : -1}
              disabled={busy}
              onClick={() => choose(item.id)}
              onKeyDown={(event) => {
                const next =
                  event.key === "ArrowDown" || event.key === "ArrowRight"
                    ? index + 1
                    : event.key === "ArrowUp" || event.key === "ArrowLeft"
                      ? index - 1
                      : event.key === "Home"
                        ? 0
                        : event.key === "End"
                          ? SCENARIOS.length - 1
                          : null;
                if (next === null) return;
                event.preventDefault();
                const target =
                  SCENARIOS[(next + SCENARIOS.length) % SCENARIOS.length];
                choose(target.id);
                document.getElementById(`tab-${target.id}`)?.focus();
              }}
            >
              <strong>{item.name}</strong>
              <small>{item.short}</small>
            </button>
          ))}
        </div>
        <p>Runs use the real gateway. Results appear as requests finish.</p>
        <button
          type="button"
          className="rail-evict"
          data-armed={evictArm.armed}
          disabled={cacheLocked || size === 0}
          onClick={evictAll}
          onBlur={evictArm.disarm}
        >
          {working === "evict"
            ? "Evicting…"
            : evictArm.armed
              ? "Confirm"
              : evicted !== null
                ? `Evicted ${evicted}`
                : "Evict all entries"}
        </button>
        {missingFixture && (
          <button
            type="button"
            className="rail-evict"
            data-armed={loadArm.armed}
            disabled={cacheLocked}
            onClick={loadFromFixture}
            onBlur={loadArm.disarm}
          >
            {working === "load" ? "Loading…" : loadArm.armed ? "Confirm" : "Load fixture"}
          </button>
        )}
      </aside>

      <div
        className="scenario-content"
        id="scenario-content"
        role="tabpanel"
        aria-labelledby={`tab-${scenario}`}
      >
        <div className="scenario-heading">
          <div>
            <h1>{current.name}</h1>
            <p>{current.detail}</p>
          </div>
          <button
            type="button"
            onClick={runScenario}
            disabled={busy || confirmCrash || working !== null}
          >
            {busy ? "Running…" : "Run scenario"}
          </button>
        </div>
        {(stats.error || lru.error) && (
          <Unreachable stale={stats.data !== null || lru.data !== null} />
        )}
        {error && (
          <div className="banner banner-bad" role="alert">
            {error}
          </div>
        )}
        {note && (
          <div className="banner banner-note" role="status">
            {note}
          </div>
        )}
        {confirmCrash && (
          <div
            className="banner banner-bad scenario-confirm"
            role="group"
            aria-label="Confirm process restart"
          >
            <strong>Stop the cache process now?</strong>
            <span>Docker will restart it. In-flight requests may fail.</span>
            <button type="button" className="danger" onClick={confirmRecovery}>
              Confirm process stop
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setConfirmCrash(false);
                setStage("Stopped before restart");
                setNote("Entry kept; the process was not stopped.");
              }}
            >
              Cancel
            </button>
          </div>
        )}

        <section className="panel scenario-flow" aria-labelledby="flow-title">
          <div className="scenario-section-heading">
            <h2 id="flow-title">Live request flow</h2>
            <span className="muted" role="status" aria-live="polite">
              {stage}
            </span>
          </div>
          <div className="scenario-map">
            <div className="scenario-node scenario-requests">
              <h3>Requests</h3>
              {requests.length === 0 ? (
                <p className="muted">Run a scenario to watch each request.</p>
              ) : (
                <ol aria-live="polite">
                  {requests.map((r) => (
                    <li key={r.id}>
                      <span className="request-index">#{r.id + 1}</span>
                      <div className="request-body">
                        <strong>{r.label}</strong>
                        <span className="request-state">
                          {r.state === "done" ? (
                            <>
                              <OutcomeChip outcome={r.outcome ?? null} /> HTTP{" "}
                              {r.status} · {fmtMs(r.latencyMs ?? null)}
                            </>
                          ) : r.state === "pending" ? (
                            "Waiting for the gateway…"
                          ) : r.state === "queued" ? (
                            "Not sent yet"
                          ) : r.state === "skipped" ? (
                            "Skipped"
                          ) : (
                            "No response"
                          )}
                        </span>
                        {r.text && (
                          <details>
                            <summary>Answer</summary>
                            <p>{r.text}</p>
                          </details>
                        )}
                      </div>
                    </li>
                  ))}
                </ol>
              )}
            </div>
            <span className="scenario-arrow" aria-hidden="true">
              →
            </span>
            <div className="scenario-node">
              <h3>Cache</h3>
              <strong>
                {stats.data
                  ? `${stats.data.size} / ${stats.data.capacity} entries`
                  : "Loading…"}
              </strong>
              <p>
                {scenario === "bypass"
                  ? "Skipped: no read or write."
                  : scenario === "replay"
                    ? "Read only: no new entry."
                    : scenario === "recovery" && busy
                      ? "Waiting for WAL recovery."
                      : "Look up, share, or store by key."}
              </p>
              <div className="scenario-wal">
                <span>Write-ahead log</span>
                <strong>
                  {stats.data ? fmtBytes(stats.data.wal_bytes) : "—"}
                </strong>
              </div>
            </div>
            <span className="scenario-arrow" aria-hidden="true">
              →
            </span>
            <div className="scenario-node">
              <h3>Upstream model</h3>
              <strong>{totals.forwarded} forwarded</strong>
              <p>
                {scenario === "replay"
                  ? "Replay never calls the model."
                  : totals.noResponse > 0
                    ? "Failed requests may also have reached upstream."
                    : `${stats.data?.inflight ?? "—"} loading`}
              </p>
            </div>
          </div>
        </section>

        {recovery && (
          <section
            className="panel scenario-recovery-panel"
            aria-labelledby="recovery-title"
          >
            <div className="scenario-section-heading">
              <h2 id="recovery-title">
                {recovery.downMs === null
                  ? "Comparison · restart unverified"
                  : "After restart"}
              </h2>
            </div>
            <dl>
              <div>
                <dt>Restored</dt>
                <dd>
                  {recovery.diff.restored} of {recovery.diff.before}
                </dd>
              </div>
              <div>
                <dt>Expiry times</dt>
                <dd>
                  {recovery.diff.expiriesIdentical ? "Unchanged" : "Changed"}
                </dd>
              </div>
              <div>
                <dt>Recency order</dt>
                <dd>{recovery.diff.sameOrder ? "Preserved" : "Changed"}</dd>
              </div>
              <div>
                <dt>Write-ahead log</dt>
                <dd>
                  {fmtBytes(recovery.walBefore)} → {fmtBytes(recovery.walAfter)}
                </dd>
              </div>
              <div>
                <dt>Downtime</dt>
                <dd>
                  {recovery.downMs === null
                    ? "Not captured"
                    : fmtMs(recovery.downMs)}
                </dd>
              </div>
            </dl>
            <details className="scenario-recovery-detail">
              <summary>Compare entry keys</summary>
              <div className="scenario-recovery-entries">
                <div>
                  <strong>Before ({recovery.before.length})</strong>
                  <ol>
                    {newestFirst(recovery.before)
                      .slice(0, 6)
                      .map((entry) => (
                        <li key={entry.key}>
                          <code>{entry.key.slice(0, 12)}…</code> ·{" "}
                          {fmtTtl(entry.ttl_remaining_ms)}
                        </li>
                      ))}
                  </ol>
                </div>
                <div>
                  <strong>After ({recovery.after.length})</strong>
                  <ol>
                    {newestFirst(recovery.after)
                      .slice(0, 6)
                      .map((entry) => (
                        <li key={entry.key}>
                          <code>{entry.key.slice(0, 12)}…</code> ·{" "}
                          {fmtTtl(entry.ttl_remaining_ms)}
                        </li>
                      ))}
                  </ol>
                </div>
              </div>
              {(recovery.before.length > 6 || recovery.after.length > 6) && (
                <p className="muted">
                  Showing the six newest entries on each side.
                </p>
              )}
            </details>
          </section>
        )}

        <section
          className="panel scenario-totals"
          aria-labelledby="totals-title"
        >
          <div className="scenario-section-heading">
            <h2 id="totals-title">Run breakdown</h2>
          </div>
          <dl>
            <div>
              <dt>Hits</dt>
              <dd>{totals.HIT}</dd>
            </div>
            <div>
              <dt>Misses</dt>
              <dd>{totals.MISS}</dd>
            </div>
            <div>
              <dt>Coalesced</dt>
              <dd>{totals.COALESCED}</dd>
            </div>
            <div>
              <dt>Forwarded</dt>
              <dd>{totals.forwarded}</dd>
            </div>
            <div>
              <dt>Errors</dt>
              <dd>{totals.non200}</dd>
            </div>
            <div>
              <dt>No response</dt>
              <dd>{totals.noResponse}</dd>
            </div>
          </dl>
        </section>

        <section className="panel scenario-cache" aria-labelledby="cache-title">
          <div className="scenario-section-heading">
            <div>
              <h2 id="cache-title">Cache state</h2>
              <p className="muted">
                Newest entries first. Each square is a slot, colored by how much
                of the entry's time to live is left.
              </p>
            </div>
            <strong>
              {stats.data
                ? `${stats.data.size} / ${stats.data.capacity} entries`
                : "— entries"}
            </strong>
          </div>
          {stats.data ? (
            <>
              <CacheGrid
                entries={entries}
                capacity={stats.data.capacity}
                selectedKey={activeKey}
                onSelect={setSelectedKey}
              />
              {lru.data !== null && entries.length === 0 && (
                <p className="muted cache-empty">
                  No entries yet. Run “Cache hit” to add one.
                </p>
              )}
            </>
          ) : (
            <div className="empty">
              {stats.loading || lru.loading
                ? "Loading cache…"
                : "Cache unavailable."}
            </div>
          )}
          {entries.length > 0 && (
            <>
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      <th>Key</th>
                      <th>Outcome</th>
                      <th>TTL</th>
                      <th className="num">Size</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shownEntries.map((entry: LruEntry) => (
                      <tr
                        key={entry.key}
                        className={activeKey === entry.key ? "sel" : undefined}
                      >
                        <td className="mono" title={entry.key}>
                          {entry.key.slice(0, 16)}…
                        </td>
                        <td>
                          <OutcomeChip
                            outcome={
                              requests.findLast((r) => r.key === entry.key)
                                ?.outcome ?? null
                            }
                          />
                        </td>
                        <td>{fmtTtl(entry.ttl_remaining_ms)}</td>
                        <td className="num">{fmtBytes(entry.size_bytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {entries.length > shownEntries.length && (
                <p className="muted">
                  Showing the six newest entries and the selected entry.
                </p>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
