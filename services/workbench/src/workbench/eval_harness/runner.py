from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import AbstractSet, Mapping, Sequence

from workbench.corpus import doc_acl_map
from workbench.db import owner_connection
from workbench.eval_harness.compare import compare_paired_scores
from workbench.eval_harness.graders import assert_zero_permission_violations
from workbench.eval_harness.judge import judge_response
from workbench.eval_harness.metrics import (
    METRIC_NAMES,
    abstention_score,
    citation_accuracy,
    exact_match_score,
    faithfulness_score,
    recall_at_k,
)
from workbench.llm import GatewayLLMClient
from workbench.models import (
    CalibrationItem,
    GoldenCase,
    JudgeVerdict,
    PairedComparisonReport,
    RAGResponse,
    ReplayMode,
    Variant,
)
from workbench.rag_sut.pipeline import run_rag


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    response: RAGResponse
    verdict: JudgeVerdict
    scores: dict[str, float | None]


def _score(case: GoldenCase, response: RAGResponse, verdict: JudgeVerdict) -> dict[str, float | None]:
    return {
        "recall_at_k": recall_at_k(case, response),
        "citation_accuracy": citation_accuracy(response),
        "abstention": abstention_score(case, response),
        "faithfulness": faithfulness_score(response, verdict),
        "exact_match": exact_match_score(case, response),
    }


def _run_case(
    case: GoldenCase,
    variant: Variant,
    client: GatewayLLMClient,
    replay_mode: ReplayMode,
    acl_map: Mapping[str, tuple[str, AbstractSet[str]]],
) -> CaseResult:
    response = run_rag(
        case.principal,
        case.query,
        variant=variant,
        replay_mode=replay_mode,
        llm_client=client,
    )
    assert_zero_permission_violations(case, response, acl_map)
    verdict = judge_response(
        client,
        case.query,
        response.retrieved,
        response.output,
        replay_mode=replay_mode,
    )
    return CaseResult(case.case_id, response, verdict, _score(case, response, verdict))


def run_variant(
    cases: Sequence[GoldenCase],
    variant: Variant,
    *,
    client: GatewayLLMClient,
    replay_mode: ReplayMode = "replay",
    workers: int = 1,
    acl_map: Mapping[str, tuple[str, AbstractSet[str]]] | None = None,
) -> list[CaseResult]:
    if acl_map is None:
        with owner_connection() as conn:
            acl_map = doc_acl_map(conn)
    if workers <= 1:
        results = [_run_case(c, variant, client, replay_mode, acl_map) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_case, c, variant, client, replay_mode, acl_map) for c in cases]
            results = [f.result() for f in futures]
    return sorted(results, key=lambda r: r.case_id)


def build_paired_report(
    baseline: Sequence[CaseResult],
    candidate: Sequence[CaseResult],
) -> PairedComparisonReport:
    base = {r.case_id: r for r in baseline}
    cand = {r.case_id: r for r in candidate}
    if len(base) != len(baseline) or len(cand) != len(candidate) or set(base) != set(cand):
        raise ValueError("Baseline and candidate must cover identical case_ids, once each")

    outcomes = {}
    for metric in METRIC_NAMES:
        base_scores: dict[str, float] = {}
        cand_scores: dict[str, float] = {}
        for case_id in base:
            b = base[case_id].scores[metric]
            c = cand[case_id].scores[metric]
            if b is None or c is None:
                continue
            base_scores[case_id] = b
            cand_scores[case_id] = c
        outcomes[metric] = compare_paired_scores(base_scores, cand_scores)
    return PairedComparisonReport(
        total_cases=len(base),
        zero_permission_violations=True,
        outcomes=outcomes,
    )


def build_items(results: Sequence[CaseResult]) -> list[CalibrationItem]:
    return [
        CalibrationItem(
            item_id=f"{r.case_id}:{r.response.variant}",
            case_id=r.case_id,
            variant=r.response.variant,
            query=r.response.query,
            retrieved=r.response.retrieved,
            output=r.response.output,
            label=None,
        )
        for r in results
    ]


def summarize(results: Sequence[CaseResult]) -> dict[str, float | None]:
    means: dict[str, float | None] = {}
    for metric in METRIC_NAMES:
        values = [r.scores[metric] for r in results if r.scores[metric] is not None]
        means[metric] = sum(values) / len(values) if values else None
    return means
