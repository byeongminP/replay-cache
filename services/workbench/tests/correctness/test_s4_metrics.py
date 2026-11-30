from __future__ import annotations

import pytest

PRINCIPAL = {"tenant_id": "alice", "roles": ["engineering"]}


def _chunk(chunk_id: str, doc_id: str, content: str):
    from workbench.models import RetrievedChunk

    return RetrievedChunk(chunk_id=chunk_id, doc_id=doc_id, tenant_id="alice", content=content, score=0.5)


def _case(*, relevant=(), expected_abstain=False, reference=None):
    from workbench.models import GoldenCase

    return GoldenCase(
        case_id="alice-direct-01",
        principal=PRINCIPAL,
        query="q",
        expected_abstain=expected_abstain,
        relevant_doc_ids=list(relevant),
        reference_answer=reference,
    )


def _response(*, retrieved=(), answer="a", abstained=False, citations=()):
    from workbench.models import RAGResponse

    return RAGResponse(
        principal=PRINCIPAL,
        query="q",
        variant="baseline",
        replay_mode="replay",
        output={
            "answer": answer,
            "abstained": abstained,
            "citations": [{"doc_id": d, "chunk_id": c, "quote": q} for d, c, q in citations],
        },
        retrieved=list(retrieved),
        sql_query="select 1",
    )


def test_s4_1_metric_names_are_the_five_specified_in_order():
    from workbench.eval_harness.metrics import METRIC_NAMES

    assert METRIC_NAMES == ("recall_at_k", "citation_accuracy", "abstention", "faithfulness", "exact_match")


def test_s4_1_recall_is_na_when_no_relevant_docs():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d1-c0", "d1", "x")])
    assert recall_at_k(_case(relevant=[]), resp) is None


def test_s4_1_recall_is_na_when_no_relevant_docs_and_nothing_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    assert recall_at_k(_case(relevant=[]), _response()) is None


def test_s4_1_recall_is_fraction_of_relevant_docs_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d1-c0", "d1", "x"), _chunk("d3-c0", "d3", "y")])
    assert recall_at_k(_case(relevant=["d1", "d2"]), resp) == 0.5


def test_s4_1_recall_is_one_when_all_relevant_docs_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d1-c0", "d1", "x"), _chunk("d2-c0", "d2", "y")])
    assert recall_at_k(_case(relevant=["d1", "d2"]), resp) == 1.0


def test_s4_1_recall_is_zero_when_no_relevant_doc_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d9-c0", "d9", "x")])
    assert recall_at_k(_case(relevant=["d1", "d2"]), resp) == 0.0


def test_s4_1_recall_is_zero_when_nothing_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    assert recall_at_k(_case(relevant=["d1"]), _response()) == 0.0


def test_s4_1_recall_ignores_non_relevant_docs():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d1-c0", "d1", "x"), _chunk("d2-c0", "d2", "y"), _chunk("d3-c0", "d3", "z")])
    assert recall_at_k(_case(relevant=["d1"]), resp) == 1.0


def test_s4_1_recall_counts_a_doc_once_however_many_of_its_chunks_were_retrieved():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d1-c0", "d1", "x"), _chunk("d1-c1", "d1", "y")])
    assert recall_at_k(_case(relevant=["d1", "d2"]), resp) == 0.5


def test_s4_1_recall_of_one_third():
    from workbench.eval_harness.metrics import recall_at_k

    resp = _response(retrieved=[_chunk("d2-c0", "d2", "x")])
    assert recall_at_k(_case(relevant=["d1", "d2", "d3"]), resp) == pytest.approx(1 / 3)


CHUNKS = [
    _chunk("d1-c0", "d1", "The quarterly forecast is 42 million."),
    _chunk("d2-c0", "d2", "Rollback requires a signed ticket."),
]


def test_s4_1_citation_accuracy_is_na_when_abstained():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, answer="ABSTAIN", abstained=True)
    assert citation_accuracy(resp) is None


def test_s4_1_citation_accuracy_is_zero_when_not_abstained_and_no_citations():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, abstained=False, citations=[])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_is_one_for_a_valid_citation():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c0", "The quarterly forecast is 42 million.")])
    assert citation_accuracy(resp) == 1.0


def test_s4_1_citation_accuracy_accepts_a_quote_that_is_a_verbatim_substring():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c0", "forecast is 42")])
    assert citation_accuracy(resp) == 1.0


def test_s4_1_citation_accuracy_rejects_a_quote_that_is_not_verbatim():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c0", "The forecast for the quarter is 42 million.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_rejects_a_quote_differing_only_in_case():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c0", "the quarterly forecast is 42 million.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_rejects_a_quote_taken_from_a_different_chunk():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c0", "Rollback requires a signed ticket.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_rejects_a_doc_id_that_does_not_match_the_chunk():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d2", "d1-c0", "The quarterly forecast is 42 million.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_rejects_a_chunk_that_was_not_retrieved():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d3", "d3-c0", "The quarterly forecast is 42 million.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_rejects_a_not_retrieved_chunk_even_if_the_quote_matches_a_retrieved_one():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(retrieved=CHUNKS, citations=[("d1", "d1-c9", "The quarterly forecast is 42 million.")])
    assert citation_accuracy(resp) == 0.0


def test_s4_1_citation_accuracy_is_valid_over_total_one_of_two():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(
        retrieved=CHUNKS,
        citations=[("d1", "d1-c0", "forecast is 42"), ("d2", "d2-c0", "Rollback needs no ticket.")],
    )
    assert citation_accuracy(resp) == 0.5


def test_s4_1_citation_accuracy_is_valid_over_total_two_of_three():
    from workbench.eval_harness.metrics import citation_accuracy

    resp = _response(
        retrieved=CHUNKS,
        citations=[
            ("d1", "d1-c0", "forecast is 42"),
            ("d2", "d2-c0", "signed ticket"),
            ("d1", "d1-c0", "made-up quote"),
        ],
    )
    assert citation_accuracy(resp) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "expected_abstain, abstained, score",
    [(True, True, 1.0), (False, False, 1.0), (True, False, 0.0), (False, True, 0.0)],
)
def test_s4_1_abstention_is_one_iff_output_matches_expectation(expected_abstain, abstained, score):
    from workbench.eval_harness.metrics import abstention_score

    resp = _response(abstained=abstained, answer="ABSTAIN" if abstained else "a")
    assert abstention_score(_case(expected_abstain=expected_abstain), resp) == score


def _verdict(faithful: bool):
    from workbench.models import JudgeVerdict

    return JudgeVerdict(faithful=faithful, abstention_correct=True, rationale="r")


def test_s4_1_faithfulness_is_one_when_judge_says_faithful():
    from workbench.eval_harness.metrics import faithfulness_score

    assert faithfulness_score(_response(abstained=False), _verdict(True)) == 1.0


def test_s4_1_faithfulness_is_zero_when_judge_says_not_faithful():
    from workbench.eval_harness.metrics import faithfulness_score

    assert faithfulness_score(_response(abstained=False), _verdict(False)) == 0.0


@pytest.mark.parametrize("faithful", [True, False])
def test_s4_1_faithfulness_is_na_when_abstained(faithful):
    from workbench.eval_harness.metrics import faithfulness_score

    resp = _response(abstained=True, answer="ABSTAIN")
    assert faithfulness_score(resp, _verdict(faithful)) is None


def test_s4_1_exact_match_is_na_without_reference_answer():
    from workbench.eval_harness.metrics import exact_match_score

    assert exact_match_score(_case(reference=None), _response(answer="anything")) is None


def test_s4_1_exact_match_is_one_when_answer_equals_reference():
    from workbench.eval_harness.metrics import exact_match_score

    assert exact_match_score(_case(reference="42 million"), _response(answer="42 million")) == 1.0


def test_s4_1_exact_match_is_zero_when_answer_differs_from_reference():
    from workbench.eval_harness.metrics import exact_match_score

    assert exact_match_score(_case(reference="42 million"), _response(answer="about 42 million")) == 0.0


def test_s4_1_exact_match_uses_grade_exact_match_whitespace_rule():
    from workbench.eval_harness.metrics import exact_match_score

    assert exact_match_score(_case(reference="42 million"), _response(answer="  42 million\n")) == 1.0
