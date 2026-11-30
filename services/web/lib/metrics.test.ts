import { test } from "node:test";
import assert from "node:assert/strict";
import {
  diffRecovery,
  fmtTtl,
  newestFirst,
  ttlColor,
  ttlFraction,
} from "./metrics.ts";
import type { LruEntry } from "./types.ts";

const lru = (key: string, expires = 5000): LruEntry => ({
  key,
  created_at_ms: 0,
  expires_at_ms: expires,
  ttl_remaining_ms: 1,
  size_bytes: 1,
});

test("diffRecovery reports loss, expiry changes and order", () => {
  const before = [lru("a"), lru("b"), lru("c")];
  assert.deepEqual(diffRecovery(before, [lru("a"), lru("b"), lru("c")]), {
    before: 3,
    restored: 3,
    lost: 0,
    expiriesIdentical: true,
    sameOrder: true,
  });
  const d = diffRecovery(before, [lru("b"), lru("a", 9999)]); // c lost, order swapped, a's expiry moved
  assert.equal(d.lost, 1);
  assert.equal(d.restored, 2);
  assert.equal(d.expiriesIdentical, false);
  assert.equal(d.sameOrder, false);
  assert.equal(diffRecovery(before, [lru("a"), lru("c")]).sameOrder, true); // a lost entry alone is not reordering
});

test("fmtTtl", () => {
  assert.equal(fmtTtl(0), "expired");
  assert.equal(fmtTtl(59_000), "59s");
  assert.equal(fmtTtl(125_000), "2m 5s");
  assert.equal(fmtTtl(3_700_000), "1h 1m");
});

test("fmtTtl switches to days at 24 h and to years at 365 d", () => {
  const H = 3_600_000;
  const D = 24 * H;
  assert.equal(fmtTtl(24 * H - 1000), "23h 59m");
  assert.equal(fmtTtl(24 * H), "1d 0h");
  assert.equal(fmtTtl(25 * H), "1d 1h");
  assert.equal(fmtTtl(364 * D + 23 * H), "364d 23h");
  assert.equal(fmtTtl(365 * D), "1y 0d");
  assert.equal(fmtTtl(365 * D + 3 * D + 5 * H), "1y 3d");
  assert.equal(fmtTtl(100 * 365 * D), "100y 0d");
});

import { caseVerdict, compareScore, outcomeShares } from "./evalview.ts";
import type { EvalRun } from "./types.ts";

const row = (b: Partial<Record<string, number | null>>, c: Partial<Record<string, number | null>>) => {
  const full = (x: Partial<Record<string, number | null>>) => ({
    scores: { recall_at_k: null, citation_accuracy: null, abstention: null, faithfulness: null, exact_match: null, ...x },
  });
  return { baseline: full(b), candidate: full(c) } as unknown as EvalRun["per_case"][number];
};

test("compareScore mirrors the server: epsilon ties, N/A when either side is null", () => {
  assert.equal(compareScore(0.5, 1), "win");
  assert.equal(compareScore(1, 0.5), "loss");
  assert.equal(compareScore(1, 1 + 1e-12), "tie");
  assert.equal(compareScore(null, 1), "na");
  assert.equal(compareScore(1, null), "na");
});

test("caseVerdict rolls metrics up and ignores N/A", () => {
  assert.equal(caseVerdict(row({ recall_at_k: 0.5 }, { recall_at_k: 1 })), "better");
  assert.equal(caseVerdict(row({ recall_at_k: 1 }, { recall_at_k: 0.5 })), "worse");
  assert.equal(caseVerdict(row({ recall_at_k: 0.5, abstention: 1 }, { recall_at_k: 1, abstention: 0 })), "mixed");
  assert.equal(caseVerdict(row({ recall_at_k: 1 }, { recall_at_k: 1, exact_match: 1 })), "same");
  assert.equal(caseVerdict(row({}, {})), "same");
});

test("outcomeShares sum to 100 and tolerate an empty comparison", () => {
  const s = outcomeShares({ wins: 3, losses: 1, ties: 6 });
  assert.deepEqual(s, { wins: 30, losses: 10, ties: 60 });
  assert.deepEqual(outcomeShares({ wins: 0, losses: 0, ties: 0 }), { wins: 0, losses: 0, ties: 0 });
});

test("ttlFraction is the share of lifetime left, clamped, and 0 for a zero lifetime", () => {
  const e = (created: number, expires: number, left: number): LruEntry => ({ ...lru("k", expires), created_at_ms: created, ttl_remaining_ms: left });
  assert.equal(ttlFraction(e(0, 1000, 250)), 0.25);
  assert.equal(ttlFraction(e(0, 1000, 5000)), 1);
  assert.equal(ttlFraction(e(0, 1000, -5)), 0);
  assert.equal(ttlFraction(e(500, 500, 0)), 0);
});

test("ttlColor runs green -> yellow -> orange -> red and clamps", () => {
  const hue = (c: string) => Number(/hsl\(([\d.]+)/.exec(c)![1]);
  assert.equal(hue(ttlColor(1)), 105);
  assert.equal(hue(ttlColor(0.6)), 44);
  assert.equal(hue(ttlColor(0.3)), 22);
  assert.equal(hue(ttlColor(0)), 2);
  assert.equal(ttlColor(2), ttlColor(1));
  assert.equal(ttlColor(-1), ttlColor(0));
  const hues = [1, 0.8, 0.6, 0.45, 0.3, 0.15, 0].map((f) => hue(ttlColor(f)));
  assert.deepEqual(hues, [...hues].sort((a, b) => b - a));
});

test("newestFirst orders by when an entry was added, not by recency of use", () => {
  const at = (key: string, created: number): LruEntry => ({ ...lru(key), created_at_ms: created });
  const mruFirst = [at("b", 2), at("a", 1), at("c", 3), at("d", 3)];
  assert.deepEqual(newestFirst(mruFirst).map((e) => e.key), ["c", "d", "b", "a"]);
  assert.deepEqual(mruFirst.map((e) => e.key), ["b", "a", "c", "d"]); // input untouched
});
