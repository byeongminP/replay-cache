import { METRICS } from "./types.ts";
import type { EvalRun, Metric } from "./types.ts";

export const METRIC_LABEL: Record<Metric, string> = {
  recall_at_k: "Recall@k",
  citation_accuracy: "Citation accuracy",
  abstention: "Abstention",
  faithfulness: "Faithfulness",
  exact_match: "Exact match",
};

export type Compare = "win" | "loss" | "tie" | "na";

/** Same epsilon as the server's `compare_paired_scores`. */
export function compareScore(baseline: number | null, candidate: number | null, eps = 1e-9): Compare {
  if (baseline === null || candidate === null) return "na";
  const d = candidate - baseline;
  return Math.abs(d) <= eps ? "tie" : d > 0 ? "win" : "loss";
}

export type CaseVerdict = "better" | "worse" | "mixed" | "same";

export function caseVerdict(row: EvalRun["per_case"][number]): CaseVerdict {
  const results = METRICS.map((m) => compareScore(row.baseline.scores[m], row.candidate.scores[m]));
  const wins = results.filter((r) => r === "win").length;
  const losses = results.filter((r) => r === "loss").length;
  if (wins && losses) return "mixed";
  return wins ? "better" : losses ? "worse" : "same";
}

export function outcomeShares(o: { wins: number; losses: number; ties: number }) {
  const total = o.wins + o.losses + o.ties;
  if (total === 0) return { wins: 0, losses: 0, ties: 0 };
  return { wins: (o.wins / total) * 100, losses: (o.losses / total) * 100, ties: (o.ties / total) * 100 };
}

export function fmtScore(v: number | null): string {
  return v === null ? "n/a" : String(Math.round(v * 100) / 100);
}
