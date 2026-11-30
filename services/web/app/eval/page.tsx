"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, getLatestEval, runEval } from "../../lib/api.ts";
import { ApiNotice } from "../../components/ApiNotice.tsx";
import { FixtureAction } from "../../components/FixtureAction.tsx";
import { Kpi } from "../../components/Kpi.tsx";
import {
  caseVerdict,
  compareScore,
  fmtScore,
  METRIC_LABEL,
  outcomeShares,
} from "../../lib/evalview.ts";
import type { CaseVerdict } from "../../lib/evalview.ts";
import { METRICS } from "../../lib/types.ts";
import type { EvalRun } from "../../lib/types.ts";

const FILTERS: { id: CaseVerdict | "all"; label: string }[] = [
  { id: "all", label: "All" },
  { id: "worse", label: "Candidate worse" },
  { id: "mixed", label: "Mixed" },
  { id: "better", label: "Candidate better" },
  { id: "same", label: "No change" },
];

export default function EvalPage() {
  const [run, setRun] = useState<EvalRun | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [filter, setFilter] = useState<CaseVerdict | "all">("all");
  const ran = useRef(false); // a run started here is newer than the "latest" fetched at mount

  useEffect(() => {
    getLatestEval().then(
      (r) => {
        if (!ran.current) setRun(r);
        setLoaded(true);
      },
      (e) => {
        if (!ran.current) setError(e);
        setLoaded(true);
      },
    );
  }, []);

  async function start() {
    ran.current = true;
    setBusy(true);
    setError(null);
    try {
      setRun(await runEval());
    } catch (e) {
      // 409 (a run is already in progress) keeps the earlier result valid; any other failure clears it.
      if (!(e instanceof ApiError && e.status === 409)) setRun(null);
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const rows = useMemo(() => {
    if (!run) return [];
    const withVerdict = run.per_case.map((c) => ({ c, v: caseVerdict(c) }));
    return filter === "all"
      ? withVerdict
      : withVerdict.filter((r) => r.v === filter);
  }, [run, filter]);
  const counts = useMemo(() => {
    const out: Record<string, number> = {
      all: run?.per_case.length ?? 0,
      better: 0,
      worse: 0,
      mixed: 0,
      same: 0,
    };
    run?.per_case.forEach((c) => {
      out[caseVerdict(c)] += 1;
    });
    return out;
  }, [run]);

  return (
    <>
      <h1>Eval</h1>
      <p className="lede">
        Baseline vs. candidate on the golden cases.
      </p>

      <div className="row" style={{ alignItems: "center", marginBottom: 16 }}>
        <button onClick={start} disabled={busy}>
          {busy ? "Running…" : run ? "Run again" : "Run eval"}
        </button>
        <span className="muted">
          {run
            ? `Last run ${new Date(run.ran_at_ms).toLocaleTimeString()}`
            : error !== null
              ? ""
              : loaded
                ? "No run yet."
                : "Loading…"}
        </span>
      </div>

      {error !== null && (
        <ApiNotice
          error={error}
          replayHint={
            <>
              The cache no longer holds the recorded fixture.
              <FixtureAction label="Load fixture and re-run" onLoaded={start} disabled={busy} />
            </>
          }
        />
      )}

      {!run && loaded && error === null && (
        <div className="panel empty">
          No results yet.
        </div>
      )}

      {run && (
        <>
          <div className="kpis">
            <Kpi
              label="Cases"
              value={String(run.cases)}
              sub="per variant"
            />
            <Kpi
              label="Permission violations"
              value={run.zero_permission_violations ? "0" : "!"}
              sub="must be 0"
            />
            <Kpi
              label="Eval time"
              value={`${run.eval_seconds.toFixed(2)} s`}
              sub={`budget ${run.budget_seconds}s`}
            />
            <Kpi
              label="Served from cache"
              value={
                run.cache ? `${run.cache.hits} / ${run.cache.requests}` : "n/a"
              }
              sub={
                !run.cache
                  ? "unavailable"
                  : `${run.cache.requests - run.cache.hits} misses`
              }
            />
          </div>

          <section className="panel">
            <h2>Results</h2>
            <div className="tablewrap">
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th className="num">Baseline</th>
                    <th className="num">Candidate</th>
                    <th className="num">Change</th>
                    <th>Cases</th>
                  </tr>
                </thead>
                <tbody>
                  {METRICS.map((m) => {
                    const b = run.baseline_means[m];
                    const c = run.means[m];
                    const o = run.outcomes[m];
                    const sh = outcomeShares(o);
                    const d = b === null || c === null ? null : c - b;
                    return (
                      <tr key={m}>
                        <td>{METRIC_LABEL[m]}</td>
                        <td className="num">{fmtScore(b)}</td>
                        <td className="num">{fmtScore(c)}</td>
                        <td
                          className={`num ${d === null ? "" : d > 1e-9 ? "dl" : d < -1e-9 ? "ls" : ""}`}
                        >
                          {d === null
                            ? "n/a"
                            : `${d > 0 ? "+" : ""}${(Math.round(d * 100) / 100).toString()}`}
                        </td>
                        <td>
                          <div
                            className="bar3"
                            role="img"
                            aria-label={`${o.wins} won, ${o.losses} lost, ${o.ties} tied`}
                          >
                            <i className="w" style={{ width: `${sh.wins}%` }} />
                            <i className="t" style={{ width: `${sh.ties}%` }} />
                            <i
                              className="l"
                              style={{ width: `${sh.losses}%` }}
                            />
                          </div>
                          <span className="muted">
                            {o.wins} won · {o.losses} lost · {o.ties} tied
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="muted">
              Counts skip cases where a metric does not apply. Exact match is strict string equality, so it is near zero for free text.
            </p>
          </section>

          <section className="panel">
            <h2>Per case</h2>
            <div
              className="seg"
              role="group"
              aria-label="Filter cases"
              style={{ marginBottom: 10, flexWrap: "wrap" }}
            >
              {FILTERS.map((f) => (
                <button
                  key={f.id}
                  aria-pressed={filter === f.id}
                  onClick={() => setFilter(f.id)}
                >
                  {f.label} ({counts[f.id]})
                </button>
              ))}
            </div>
            {rows.length === 0 ? (
              <div className="empty">None.</div>
            ) : (
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      <th>Case</th>
                      <th>Question</th>
                      <th>Identity</th>
                      <th>Verdict</th>
                      {METRICS.map((m) => (
                        <th key={m} className="num">
                          {METRIC_LABEL[m]}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(({ c, v }) => (
                      <tr key={c.case_id}>
                        <td className="mono">{c.case_id}</td>
                        <td className="q">
                          {c.query}
                          {c.expected_abstain && (
                            <span className="muted"> · should refuse</span>
                          )}
                        </td>
                        <td>
                          {c.principal.tenant_id}
                          <div className="muted">
                            {c.principal.roles.join(", ")}
                          </div>
                        </td>
                        <td>
                          {v === "better"
                            ? "Better"
                            : v === "worse"
                              ? "Worse"
                              : v === "mixed"
                                ? "Mixed"
                                : "Same"}
                        </td>
                        {METRICS.map((m) => {
                          const r = compareScore(
                            c.baseline.scores[m],
                            c.candidate.scores[m],
                          );
                          return (
                            <td
                              key={m}
                              className={`num ${r === "win" ? "dl" : r === "loss" ? "ls" : ""}`}
                            >
                              {fmtScore(c.baseline.scores[m])} →{" "}
                              {fmtScore(c.candidate.scores[m])}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </>
  );
}
