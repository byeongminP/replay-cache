"use client";
import { useEffect, useMemo, useState } from "react";
import { ApiNotice } from "../../components/ApiNotice.tsx";
import { FixtureAction } from "../../components/FixtureAction.tsx";
import { getCases, playgroundQuery } from "../../lib/api.ts";
import type {
  GoldenCaseView,
  PlaygroundResult,
  ReplayMode,
  Variant,
} from "../../lib/types.ts";
import { useMeta } from "../../lib/useMeta.ts";

const VARIANTS: { id: Variant; hint: string }[] = [
  { id: "baseline", hint: "Full-text ranking only." },
  {
    id: "candidate",
    hint: "Full-text plus embedding distance, with strict quoted citations.",
  },
];
const MODES: ReplayMode[] = ["replay", "auto"];

/** SQL lines that enforce access control, highlighted in the trace. */
const ACL_LINE = /tenant_id = %s|doc_roles|r\.doc_id|r\.role/;

export default function Playground() {
  const meta = useMeta();
  const tenants = meta?.tenants ?? ["alice", "bob", "charlie"];
  const allRoles = meta?.roles ?? ["public", "engineering", "finance", "exec"];

  const [cases, setCases] = useState<GoldenCaseView[]>([]);
  const [tenant, setTenant] = useState("alice");
  const [roles, setRoles] = useState<string[]>(["engineering"]);
  const [query, setQuery] = useState("");
  const [variant, setVariant] = useState<Variant>("candidate");
  const [mode, setMode] = useState<ReplayMode>("replay");
  const [k, setK] = useState("5");
  const [preset, setPreset] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<PlaygroundResult | null>(null);
  const [showHidden, setShowHidden] = useState(true);

  useEffect(() => {
    getCases().then(setCases, () => undefined);
  }, []);

  function pickPreset(id: string) {
    setPreset(id);
    const c = cases.find((x) => x.case_id === id);
    if (!c) return;
    setTenant(c.principal.tenant_id);
    setRoles(c.principal.roles);
    setQuery(c.query);
  }

  const toggleRole = (r: string) =>
    setRoles((cur) =>
      cur.includes(r) ? cur.filter((x) => x !== r) : [...cur, r],
    );
  const kNum = Math.max(1, Math.min(50, Number.parseInt(k, 10) || 5));
  const canSend = !busy && roles.length > 0 && query.trim() !== "";

  async function send() {
    setBusy(true);
    setError(null);
    try {
      setResult(
        await playgroundQuery({
          principal: { tenant_id: tenant, roles },
          query: query.trim(),
          variant,
          replayMode: mode,
          k: kNum,
        }),
      );
    } catch (e) {
      setResult(null);
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const visibleCount = result?.acl.docs.filter((d) => d.visible).length ?? 0;
  const docs = useMemo(() => {
    if (!result) return [];
    const sorted = [...result.acl.docs].sort(
      (a, b) => Number(b.visible) - Number(a.visible),
    );
    return showHidden ? sorted : sorted.filter((d) => d.visible);
  }, [result, showHidden]);
  const retrievedDocs = new Set(
    result?.response.retrieved.map((c) => c.doc_id),
  );

  return (
    <>
      <h1>Playground</h1>
      <p className="lede">
        Ask as a specific tenant and role set, and see exactly which documents
        you can read.
      </p>

      <div className="twocol">
        <section className="panel">
          <h2>Ask</h2>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (canSend) send();
            }}
          >
            <label htmlFor="preset">Start from a golden case (optional)</label>
            <select
              id="preset"
              value={preset}
              onChange={(e) => pickPreset(e.target.value)}
            >
              <option value="">Choose a case…</option>
              {cases.map((c) => (
                <option key={c.case_id} value={c.case_id}>
                  {c.case_id} · {c.query}
                </option>
              ))}
            </select>

            <div style={{ marginTop: 12 }}>
              <label id="tenant-label">Tenant</label>
              <div className="seg" role="group" aria-labelledby="tenant-label">
                {tenants.map((t) => (
                  <button
                    type="button"
                    key={t}
                    aria-pressed={tenant === t}
                    onClick={() => setTenant(t)}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>

            <fieldset className="checks">
              <legend>Roles</legend>
              {allRoles.map((r) => (
                <label key={r} className="check">
                  <input
                    type="checkbox"
                    checked={roles.includes(r)}
                    onChange={() => toggleRole(r)}
                  />
                  {r}
                </label>
              ))}
              {roles.length === 0 && (
                <span className="muted" role="alert">
                  Pick at least one role.
                </span>
              )}
            </fieldset>

            <label htmlFor="query" style={{ marginTop: 12 }}>
              Question
            </label>
            <textarea
              id="query"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="vacation days per year employees"
              required
            />

            <div className="row" style={{ marginTop: 12 }}>
              <div>
                <label id="variant-label">Variant</label>
                <div
                  className="seg"
                  role="group"
                  aria-labelledby="variant-label"
                >
                  {VARIANTS.map((v) => (
                    <button
                      type="button"
                      key={v.id}
                      aria-pressed={variant === v.id}
                      onClick={() => setVariant(v.id)}
                    >
                      {v.id}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label id="mode-label">Mode</label>
                <div className="seg" role="group" aria-labelledby="mode-label">
                  {MODES.map((m) => (
                    <button
                      type="button"
                      key={m}
                      aria-pressed={mode === m}
                      onClick={() => setMode(m)}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
              <div style={{ width: 80 }}>
                <label htmlFor="k">Chunks</label>
                <input
                  id="k"
                  inputMode="numeric"
                  value={k}
                  onChange={(e) => setK(e.target.value)}
                  onBlur={() => setK(String(kNum))}
                />
              </div>
            </div>
            <div className="muted" style={{ marginTop: 6 }}>
              {VARIANTS.find((v) => v.id === variant)?.hint}{" "}
              {mode === "replay"
                ? "Replay serves pre-recorded answers only."
                : "Auto calls the model on a miss."}
            </div>

            <div style={{ marginTop: 16 }}>
              <button type="submit" disabled={!canSend}>
                {busy ? "Asking…" : "Ask"}
              </button>
            </div>
          </form>
        </section>

        <section className="panel" aria-live="polite">
          <h2>Answer</h2>
          {error !== null && (
            <ApiNotice
              error={error}
              replayHint={
                <>
                  Pick a golden case above and load the fixture, or switch to <strong>auto</strong> mode with a Gemini
                  key configured.
                  <FixtureAction doneText="Loaded. Ask again." />
                </>
              }
            />
          )}
          {!result && error === null && (
            <div className="empty">
              Ask a question to see the answer and its access trace.
            </div>
          )}
          {result && (
            <>
              <div className="row" style={{ alignItems: "center" }}>
                <span
                  className={`chip ${result.response.output.abstained ? "chip-bypass" : "chip-hit"}`}
                >
                  <span className="dot" aria-hidden />
                  {result.response.output.abstained ? "Abstained" : "Answered"}
                </span>
                <span className="muted">
                  {result.response.variant} · {result.response.replay_mode} ·{" "}
                  {result.response.retrieved.length} chunks
                </span>
              </div>
              <div className="answer" style={{ marginTop: 10 }}>
                {result.response.output.answer}
              </div>
              {result.response.output.abstained && (
                <p className="muted">
                  The model declined to answer from the documents you can read.
                </p>
              )}
              {result.response.output.citations.length > 0 && (
                <>
                  <h2 style={{ marginTop: 14 }}>Citations</h2>
                  <ul className="cites">
                    {result.response.output.citations.map((c, i) => (
                      <li key={i}>
                        <code>{c.doc_id}</code>{" "}
                        <span className="muted">· {c.chunk_id}</span>
                        <blockquote>{c.quote}</blockquote>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </>
          )}
        </section>
      </div>

      {result && (
        <>
          <section className="panel">
            <h2>Retrieved chunks</h2>
            {result.response.retrieved.length === 0 ? (
              <div className="empty">
                Nothing you can read matched the question.
              </div>
            ) : (
              <ol className="chunks">
                {result.response.retrieved.map((c) => (
                  <li key={c.chunk_id}>
                    <div>
                      <code>{c.chunk_id}</code>{" "}
                      <span className="muted">
                        · score {c.score.toFixed(3)} · tenant {c.tenant_id}
                      </span>
                    </div>
                    <div className="chunk-text">{c.content}</div>
                  </li>
                ))}
              </ol>
            )}
          </section>

          <section className="panel" aria-label="Access trace">
            <h2>Access trace</h2>
            {result.acl.violations.length > 0 ? (
              <div className="banner banner-bad" role="alert">
                <strong>Violation.</strong>{" "}
                {result.acl.violations
                  .map((v) => `${v.doc_id} (${v.via})`)
                  .join(", ")}{" "}
                is outside this identity’s view. The invariant is broken.
              </div>
            ) : (
              <div className="banner banner-ok">
                <strong>{result.response.principal.tenant_id}</strong> with{" "}
                <strong>{result.response.principal.roles.join(", ")}</strong>{" "}
                can read {visibleCount} of {result.acl.docs.length} documents.
                Retrieval returned {result.response.retrieved.length} chunks
                from {retrievedDocs.size} documents, all inside that set.
              </div>
            )}
            <label className="check" style={{ marginBottom: 8 }}>
              <input
                type="checkbox"
                checked={showHidden}
                onChange={(e) => setShowHidden(e.target.checked)}
              />
              Show hidden documents ({result.acl.docs.length - visibleCount})
            </label>
            <div className="tablewrap">
              <table>
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Tenant</th>
                    <th>Allowed roles</th>
                    <th>Access</th>
                    <th className="num">Chunks retrieved</th>
                    <th>Cited</th>
                  </tr>
                </thead>
                <tbody>
                  {docs.map((d) => (
                    <tr
                      key={d.doc_id}
                      className={
                        d.visible
                          ? d.retrieved_chunks > 0
                            ? "sel"
                            : undefined
                          : "dim"
                      }
                    >
                      <td>
                        {d.title} <span className="muted mono">{d.doc_id}</span>
                      </td>
                      <td>{d.tenant_id}</td>
                      <td>{d.roles.join(", ")}</td>
                      <td>
                        {d.visible ? (
                          <span className="chip chip-hit">
                            <span className="dot" aria-hidden />
                            Visible
                          </span>
                        ) : (
                          <span className="chip">
                            <span className="dot" aria-hidden />
                            Hidden · {d.hidden_reason}
                          </span>
                        )}
                      </td>
                      <td className="num">{d.retrieved_chunks || "–"}</td>
                      <td>{d.cited ? "Yes" : "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <details style={{ marginTop: 12 }}>
              <summary>
                The ranking query (access control lines highlighted)
              </summary>
              <pre className="raw sql">
                {result.response.sql_query.split("\n").map((line, i) => (
                  <span
                    key={i}
                    className={ACL_LINE.test(line) ? "hl" : undefined}
                  >
                    {line + "\n"}
                  </span>
                ))}
              </pre>
              <p className="muted">
                The tenant and role conditions sit in the same{" "}
                <code>WHERE</code> as the ranking and <code>LIMIT</code>.
              </p>
            </details>
          </section>
        </>
      )}
    </>
  );
}
