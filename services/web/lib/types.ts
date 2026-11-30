// Mirrors services/replay-cache/replay_cache/{models,request_log}.py.
export const OUTCOMES = [
  "HIT",
  "MISS",
  "COALESCED",
  "BYPASS",
  "REFRESH",
  "REPLAY_MISS",
  "REJECTED",
  "ERROR",
] as const;
export type Outcome = (typeof OUTCOMES)[number];

export interface Stats {
  size: number;
  capacity: number;
  hits: number;
  misses: number;
  coalesced: number;
  evictions: number;
  expirations: number;
  inflight: number;
  wal_bytes: number;
}

export interface FixtureStatus {
  configured: boolean;
  available: number; // live entries in the recorded fixture
  present: number; // how many of them the cache holds now
}

export interface LruEntry {
  key: string;
  created_at_ms: number;
  expires_at_ms: number;
  ttl_remaining_ms: number;
  size_bytes: number;
}

export interface RequestEntry {
  ts_ms: number;
  method: string;
  path: string;
  mode: string;
  outcome: Outcome;
  status: number;
  key: string | null;
  latency_ms: number;
}

export type ReplayMode = "auto" | "refresh" | "bypass" | "replay";

// Mirrors services/workbench/src/workbench/api/insight.py.

export type Variant = "baseline" | "candidate";

export interface Principal {
  tenant_id: string;
  roles: string[];
}

export interface Meta {
  gen_model: string;
  embed_model: string;
  tenants: string[];
  roles: string[];
}

export interface GoldenCaseView {
  case_id: string;
  principal: Principal;
  query: string;
  expected_abstain: boolean;
  relevant_doc_ids: string[];
  forbidden_doc_ids: string[];
}

export interface AclDoc {
  doc_id: string;
  title: string;
  tenant_id: string;
  roles: string[];
  visible: boolean;
  hidden_reason: "other tenant" | "missing role" | null;
  retrieved_chunks: number;
  cited: boolean;
}

export interface PlaygroundResult {
  response: {
    principal: Principal;
    query: string;
    variant: Variant;
    replay_mode: ReplayMode;
    output: { answer: string; abstained: boolean; citations: { doc_id: string; chunk_id: string; quote: string }[] };
    retrieved: { chunk_id: string; doc_id: string; tenant_id: string; content: string; score: number }[];
    sql_query: string;
  };
  acl: { docs: AclDoc[]; violations: { doc_id: string; via: "retrieved" | "cited" }[] };
}

export const METRICS = ["recall_at_k", "citation_accuracy", "abstention", "faithfulness", "exact_match"] as const;
export type Metric = (typeof METRICS)[number];

export interface VariantRow {
  scores: Record<Metric, number | null>;
  abstained: boolean;
  retrieved: number;
  citations: number;
  faithful: boolean;
  rationale: string;
}

export interface EvalRun {
  mode: "replay";
  ran_at_ms: number;
  cases: number;
  zero_permission_violations: boolean;
  outcomes: Record<Metric, { wins: number; losses: number; ties: number }>;
  means: Record<Metric, number | null>;
  baseline_means: Record<Metric, number | null>;
  per_case: {
    case_id: string;
    query: string;
    principal: Principal;
    expected_abstain: boolean;
    baseline: VariantRow;
    candidate: VariantRow;
  }[];
  eval_seconds: number;
  budget_seconds: number;
  cache: { requests: number; hits: number; misses: number; coalesced: number } | null;
}
