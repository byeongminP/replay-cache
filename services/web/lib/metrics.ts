import type { LruEntry } from "./types.ts";

export interface RecoveryDiff {
  before: number;
  restored: number;
  lost: number;
  expiriesIdentical: boolean;
  sameOrder: boolean;
}

/** Both listings are MRU first. */
export function diffRecovery(before: LruEntry[], after: LruEntry[]): RecoveryDiff {
  const afterByKey = new Map(after.map((e) => [e.key, e]));
  const kept = before.filter((e) => afterByKey.has(e.key));
  const afterOrder = after.map((e) => e.key).filter((k) => kept.some((e) => e.key === k));
  return {
    before: before.length,
    restored: kept.length,
    lost: before.length - kept.length,
    expiriesIdentical: kept.every((e) => afterByKey.get(e.key)!.expires_at_ms === e.expires_at_ms),
    sameOrder: kept.every((e, i) => e.key === afterOrder[i]),
  };
}

export function fmtMs(ms: number | null): string {
  if (ms === null) return "n/a";
  if (ms < 0.01) return "<0.01 ms";
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

const DAY_S = 86_400;
const YEAR_S = 365 * DAY_S;

/** Two units: seconds up to years. A year is 365 days. */
export function fmtTtl(ms: number): string {
  const s = Math.floor(ms / 1000);
  if (s <= 0) return "expired";
  if (s >= YEAR_S) return `${Math.floor(s / YEAR_S)}y ${Math.floor((s % YEAR_S) / DAY_S)}d`;
  if (s >= DAY_S) return `${Math.floor(s / DAY_S)}d ${Math.floor((s % DAY_S) / 3600)}h`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h > 0) return `${h}h ${m}m`;
  return m > 0 ? `${m}m ${s % 60}s` : `${s}s`;
}

export function ttlFraction(e: LruEntry): number {
  const total = e.expires_at_ms - e.created_at_ms;
  if (total <= 0) return 0;
  return Math.min(1, Math.max(0, e.ttl_remaining_ms / total));
}

/** Opacity of the slot fills, so the cells look see-through against the card background. */
const TTL_ALPHA = 0.6;

// [fraction of TTL left, hue, saturation %, lightness %]
const TTL_STOPS: readonly (readonly [number, number, number, number])[] = [
  [1, 105, 62, 38],
  [0.6, 44, 90, 50],
  [0.3, 22, 90, 52],
  [0, 2, 75, 50],
];

export function ttlColor(fraction: number): string {
  const f = Math.min(1, Math.max(0, fraction));
  for (let i = 0; i < TTL_STOPS.length - 1; i++) {
    const [fa, ...a] = TTL_STOPS[i];
    const [fb, ...b] = TTL_STOPS[i + 1];
    if (f <= fa && f >= fb) {
      const t = fa === fb ? 0 : (fa - f) / (fa - fb);
      const [h, s, l] = a.map((v, j) => Math.round((v + (b[j] - v) * t) * 10) / 10);
      return `hsl(${h} ${s}% ${l}% / ${TTL_ALPHA})`;
    }
  }
  const [, h, s, l] = TTL_STOPS[TTL_STOPS.length - 1];
  return `hsl(${h} ${s}% ${l}% / ${TTL_ALPHA})`;
}

/** Orders by creation time, not recency of use; the key breaks ties so the order is stable. */
export function newestFirst(entries: LruEntry[]): LruEntry[] {
  return [...entries].sort((a, b) => b.created_at_ms - a.created_at_ms || (a.key < b.key ? -1 : 1));
}
