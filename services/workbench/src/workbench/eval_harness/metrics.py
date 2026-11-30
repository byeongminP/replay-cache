from __future__ import annotations

from workbench.eval_harness.graders import grade_exact_match
from workbench.models import GoldenCase, JudgeVerdict, RAGResponse

METRIC_NAMES: tuple[str, ...] = ("recall_at_k", "citation_accuracy", "abstention", "faithfulness", "exact_match")


def recall_at_k(case: GoldenCase, response: RAGResponse) -> float | None:
    if not case.relevant_doc_ids:
        return None
    retrieved_docs = {chunk.doc_id for chunk in response.retrieved}
    hits = sum(1 for doc_id in set(case.relevant_doc_ids) if doc_id in retrieved_docs)
    return hits / len(set(case.relevant_doc_ids))


def citation_accuracy(response: RAGResponse) -> float | None:
    if response.output.abstained:
        return None
    citations = response.output.citations
    if not citations:
        return 0.0
    chunks = {chunk.chunk_id: chunk for chunk in response.retrieved}
    valid = 0
    for citation in citations:
        chunk = chunks.get(citation.chunk_id)
        if chunk is None or chunk.doc_id != citation.doc_id:
            continue
        if citation.quote and citation.quote in chunk.content:
            valid += 1
    return valid / len(citations)


def abstention_score(case: GoldenCase, response: RAGResponse) -> float:
    return 1.0 if response.output.abstained == case.expected_abstain else 0.0


def faithfulness_score(response: RAGResponse, verdict: JudgeVerdict) -> float | None:
    if response.output.abstained:
        return None
    return 1.0 if verdict.faithful else 0.0


def exact_match_score(case: GoldenCase, response: RAGResponse) -> float | None:
    if case.reference_answer is None:
        return None
    return 1.0 if grade_exact_match(response.output.answer, case.reference_answer) else 0.0
