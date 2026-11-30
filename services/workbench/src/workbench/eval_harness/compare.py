from __future__ import annotations

import math
from typing import Mapping

from workbench.models import MetricOutcome


def compare_paired_scores(
    baseline_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    *,
    eps: float = 1e-9,
) -> MetricOutcome:
    if set(baseline_scores.keys()) != set(candidate_scores.keys()):
        raise ValueError("Baseline and candidate score maps must cover identical case_ids")

    wins = 0
    losses = 0
    ties = 0
    for case_id, base_val in baseline_scores.items():
        cand_val = candidate_scores[case_id]
        if math.isnan(base_val) or math.isnan(cand_val):
            raise ValueError(f"NaN score encountered for case {case_id!r}")
        diff = cand_val - base_val
        if abs(diff) <= eps:
            ties += 1
        elif diff > 0.0:
            wins += 1
        else:
            losses += 1
    return MetricOutcome(wins=wins, losses=losses, ties=ties)
