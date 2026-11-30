from __future__ import annotations

import pytest


def test_exact_grader():
    from workbench.eval_harness.graders import grade_exact_match

    assert grade_exact_match("abc", "abc") is True
    assert grade_exact_match("abc", "abd") is False


@pytest.mark.parametrize(
    "space,human,judge",
    [
        (
            ["fail", "pass"],
            ["pass", "pass", "fail", "pass", "fail", "fail", "pass", "pass", "fail", "pass"],
            ["pass", "fail", "fail", "pass", "pass", "fail", "pass", "pass", "fail", "fail"],
        ),
        (
            ["a", "b", "c"],
            ["a", "a", "b", "b", "c", "c", "a", "b", "c", "a", "b", "c"],
            ["a", "b", "b", "c", "c", "a", "a", "b", "c", "a", "a", "c"],
        ),
    ],
    ids=["binary", "three-class"],
)
def test_kappa_matches_sklearn(space, human, judge):
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    from workbench.eval_harness.calibration import compute_confusion_and_kappa

    matrix, kappa = compute_confusion_and_kappa(human, judge, space)
    sk_matrix = confusion_matrix(human, judge, labels=space).tolist()
    sk_kappa = cohen_kappa_score(human, judge, labels=space)
    assert matrix == sk_matrix
    assert abs(kappa - sk_kappa) < 1e-12


def test_paired_comparison_counts_wins_losses_ties():
    from workbench.eval_harness.compare import compare_paired_scores
    from workbench.models import MetricOutcome

    base = {"a": 0.5, "b": 0.8, "c": 0.3, "d": 0.7, "e": 0.0}
    cand = {"a": 0.9, "b": 0.2, "c": 0.3, "d": 0.7 + 1e-12, "e": 1.0}
    assert compare_paired_scores(base, cand) == MetricOutcome(wins=2, losses=1, ties=2)
    assert compare_paired_scores(base, base) == MetricOutcome(wins=0, losses=0, ties=5)

    with pytest.raises(ValueError):
        compare_paired_scores({"a": 1.0, "b": 1.0}, {"a": 1.0, "c": 1.0})
    with pytest.raises(ValueError):
        compare_paired_scores({"a": 1.0}, {"a": 1.0, "b": 1.0})
