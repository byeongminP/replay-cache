import type { Outcome } from "../lib/types.ts";

const KNOWN = new Set<string>(["HIT", "MISS", "COALESCED", "BYPASS", "REFRESH", "REPLAY_MISS", "REJECTED", "ERROR"]);

export function OutcomeChip({ outcome }: { outcome: Outcome | string | null }) {
  if (!outcome) return <span className="chip chip-none">no header</span>;
  const cls = KNOWN.has(outcome) ? outcome.toLowerCase() : "none";
  return (
    <span className={`chip chip-${cls}`}>
      <span className="dot" aria-hidden />
      {outcome.replace("_", " ")}
    </span>
  );
}
