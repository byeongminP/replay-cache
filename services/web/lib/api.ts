import type {
  EvalRun,
  FixtureStatus,
  GoldenCaseView,
  LruEntry,
  Meta,
  PlaygroundResult,
  Principal,
  ReplayMode,
  RequestEntry,
  Stats,
  Variant,
} from "./types.ts";

export const UI_CLIENT_KEY = "ui-demo"; // logical key; replay-cache swaps in the real upstream key
export const DEFAULT_MODEL = "gemini-3.5-flash-lite";

/** Non-2xx response; `code`/`detail` come from the JSON body when present. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string | null,
    readonly detail: string | null,
    message: string,
  ) {
    super(message);
  }
}

/** Short, user-facing cause of a failed call. */
export function reasonOf(e: unknown): string {
  return e instanceof ApiError ? (e.code ?? e.message) : e instanceof Error ? e.message : String(e);
}

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(5000), ...init });
  if (!res.ok) {
    let code: string | null = null;
    let detail: string | null = null;
    try {
      const body = await res.json();
      code = typeof body?.error === "string" ? body.error : null;
      const d = body?.detail;
      detail = typeof d === "string" ? d : d ? JSON.stringify(d) : null;
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(res.status, code, detail, `${init?.method ?? "GET"} ${url} -> ${res.status}`);
  }
  return (await res.json()) as T;
}

const post = <T>(url: string, body: unknown, timeoutMs: number) =>
  json<T>(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });

/** nginx adds the admin token on these routes and refuses a POST without this header. */
const ADMIN_HEADERS = { "x-replay-admin": "1" };

export const getStats = () => json<Stats>("/__replay/stats");
export const clearCache = () =>
  json<{ evicted: number }>("/__replay/clear", { method: "POST", headers: ADMIN_HEADERS });
export const getFixture = () => json<FixtureStatus>("/__replay/fixture");
/** Replaces the cache contents with the recorded fixture. */
export const loadFixture = () =>
  json<{ loaded: number }>("/__replay/fixture", { method: "POST", headers: ADMIN_HEADERS });
export const getLru = async () => (await json<{ entries: LruEntry[] }>("/__replay/lru")).entries;
export const getRequests = async (limit = 200) =>
  (await json<{ requests: RequestEntry[] }>(`/__replay/requests?limit=${limit}`)).requests;

export async function isHealthy(timeoutMs = 1000): Promise<boolean> {
  try {
    const res = await fetch("/__replay/health", { cache: "no-store", signal: AbortSignal.timeout(timeoutMs) });
    return res.ok;
  } catch {
    return false;
  }
}

/** Returns the HTTP status; 202 = crashing, 403 = disabled. */
export async function crash(): Promise<number> {
  const res = await fetch("/__replay/crash", { method: "POST", headers: ADMIN_HEADERS, signal: AbortSignal.timeout(5000) });
  return res.status;
}

export interface GenerateArgs {
  prompt: string;
  model: string;
  mode: ReplayMode;
  ttlSeconds?: number;
  clientKey?: string;
}
export interface GenerateResult {
  status: number;
  outcome: string | null; // x-replay-cache
  key: string | null; // x-replay-key
  latencyMs: number;
  text: string | null;
  body: unknown;
}

export async function generate(a: GenerateArgs): Promise<GenerateResult> {
  const headers: Record<string, string> = {
    "content-type": "application/json",
    "x-goog-api-key": a.clientKey || UI_CLIENT_KEY,
    "x-replay-mode": a.mode,
  };
  if (a.ttlSeconds) headers["x-replay-ttl"] = String(a.ttlSeconds);
  const t0 = performance.now();
  const res = await fetch(`/v1beta/models/${encodeURIComponent(a.model)}:generateContent`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      contents: [{ role: "user", parts: [{ text: a.prompt }] }],
      generationConfig: { temperature: 0 },
    }),
    signal: AbortSignal.timeout(70_000),
  });
  const latencyMs = performance.now() - t0;
  const raw = await res.text();
  let body: unknown = raw;
  try {
    body = JSON.parse(raw);
  } catch {
    /* keep raw text */
  }
  const text =
    (body as { candidates?: { content?: { parts?: { text?: string }[] } }[] })?.candidates?.[0]?.content
      ?.parts?.[0]?.text ?? null;
  return {
    status: res.status,
    outcome: res.headers.get("x-replay-cache"),
    key: res.headers.get("x-replay-key"),
    latencyMs,
    text,
    body,
  };
}

export interface StampedeResult {
  concurrency: number;
  elapsed_ms: number;
  status_counts: Record<string, number>;
}

export const stampede = (concurrency: number, prompt: string, mode: ReplayMode) =>
  json<StampedeResult>("/api/probes/stampede", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ concurrency, prompt, replay_mode: mode }),
    signal: AbortSignal.timeout(40_000),
  });

export const getMeta = () => json<Meta>("/api/meta");
export const getCases = async () => (await json<{ cases: GoldenCaseView[] }>("/api/cases")).cases;

export interface PlaygroundArgs {
  principal: Principal;
  query: string;
  variant: Variant;
  replayMode: ReplayMode;
  k: number;
}
export const playgroundQuery = (a: PlaygroundArgs) =>
  post<PlaygroundResult>(
    "/api/playground/query",
    { principal: a.principal, query: a.query, variant: a.variant, replay_mode: a.replayMode, k: a.k },
    70_000,
  );

export const runEval = () => post<EvalRun>("/api/eval/runs", undefined, 70_000);
export const getLatestEval = async () => (await json<{ run: EvalRun | null }>("/api/eval/runs/latest")).run;
