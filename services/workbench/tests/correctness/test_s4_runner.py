from __future__ import annotations

import re
from typing import Any, Callable

import pytest

from support import RecordingFakeLLM, fake_embed

METRICS = ("recall_at_k", "citation_accuracy", "abstention", "faithfulness", "exact_match")
PRINCIPAL = {"tenant_id": "alice", "roles": ["engineering"]}


CHUNK_MARKER = re.compile(r"\[doc_id=(\S+) chunk_id=(\S+)\]")


class RunnerFakeLLM(RecordingFakeLLM):
    """Identifies chunks by the [doc_id= chunk_id=] header: identical text exists in several tenants' documents."""

    def __init__(self, known_chunks, *, faithful_fn: Callable[[str], bool] = lambda prompt: True, **kw: Any) -> None:
        super().__init__(known_chunks, **kw)
        self.faithful_fn = faithful_fn
        self.judge_calls: list[dict[str, Any]] = []
        self._content = {chunk_id: content for _, chunk_id, content in known_chunks}

    def generate_structured(self, prompt, *, system_instruction, response_schema, replay_mode="auto"):
        from workbench.models import JudgeVerdict

        self.generate_calls.append({"prompt": prompt, "system_instruction": system_instruction, "replay_mode": replay_mode})
        if response_schema is JudgeVerdict:
            self.judge_calls.append({"prompt": prompt, "replay_mode": replay_mode})
            return JudgeVerdict(faithful=self.faithful_fn(prompt), abstention_correct=True, rationale="fake")
        if self.cite_doc_id is not None:
            doc_id, chunk_id, quote = self.cite_doc_id, f"{self.cite_doc_id}-c0", "cited"
        else:
            match = CHUNK_MARKER.search(prompt)
            if match is None:
                return response_schema.model_validate({"answer": "ABSTAIN", "abstained": True, "citations": []})
            doc_id, chunk_id = match.groups()
            quote = self._content[chunk_id][:60]
        return response_schema.model_validate(
            {
                "answer": quote,
                "abstained": False,
                "citations": [{"doc_id": doc_id, "chunk_id": chunk_id, "quote": quote}],
            }
        )


@pytest.fixture(scope="module")
def env(seeded_scratch_db):
    import psycopg

    from workbench.corpus import doc_acl_map, embed_missing, load_corpus, load_golden_cases

    with psycopg.connect(seeded_scratch_db.owner_dsn) as conn:
        embed_missing(conn, fake_embed)
        conn.commit()
        acl = doc_acl_map(conn)
    corpus = load_corpus()
    chunks = [(d.doc_id, f"{d.doc_id}-c{i}", text) for d in corpus.documents for i, text in enumerate(d.chunks)]
    patch = pytest.MonkeyPatch()
    patch.setenv("OWNER_DATABASE_URL", seeded_scratch_db.owner_dsn)
    patch.setenv("DATABASE_URL", seeded_scratch_db.app_dsn)
    try:
        yield {"acl": acl, "chunks": chunks, "cases": load_golden_cases(), "corpus": corpus}
    finally:
        patch.undo()


@pytest.fixture(scope="module")
def full_run(env):
    from workbench.eval_harness.runner import run_variant

    client = RunnerFakeLLM(env["chunks"], faithful_fn=lambda prompt: False)
    cases = list(reversed(env["cases"]))
    results = {
        v: run_variant(cases, v, client=client, workers=4, acl_map=env["acl"]) for v in ("baseline", "candidate")
    }
    return {"results": results, "client": client, "cases": env["cases"]}


@pytest.mark.parametrize("variant", ["baseline", "candidate"])
def test_s4_3_run_variant_returns_one_result_per_case_sorted_by_case_id(full_run, variant):
    ids = [r.case_id for r in full_run["results"][variant]]
    assert ids == sorted(c.case_id for c in full_run["cases"])


@pytest.mark.parametrize("variant", ["baseline", "candidate"])
def test_s4_3_run_variant_results_carry_the_variant_and_matching_case(full_run, variant):
    queries = {c.case_id: c.query for c in full_run["cases"]}
    for r in full_run["results"][variant]:
        assert r.response.variant == variant
        assert r.response.query == queries[r.case_id]


def test_s4_3_run_variant_scores_have_exactly_the_metric_keys(full_run):
    for r in full_run["results"]["baseline"]:
        assert set(r.scores) == set(METRICS)


def test_s4_3_run_variant_abstention_score_matches_hand_computation(full_run):
    cases = {c.case_id: c for c in full_run["cases"]}
    for variant in ("baseline", "candidate"):
        for r in full_run["results"][variant]:
            expected = 1.0 if r.response.output.abstained == cases[r.case_id].expected_abstain else 0.0
            assert r.scores["abstention"] == expected


def test_s4_3_run_variant_faithfulness_comes_from_the_judge_and_is_na_when_abstained(full_run):
    for variant in ("baseline", "candidate"):
        for r in full_run["results"][variant]:
            assert r.verdict.faithful is False
            assert r.scores["faithfulness"] == (None if r.response.output.abstained else 0.0)


def test_s4_3_run_variant_exact_match_is_na_exactly_for_cases_without_reference(full_run):
    cases = {c.case_id: c for c in full_run["cases"]}
    for r in full_run["results"]["baseline"]:
        assert (r.scores["exact_match"] is None) == (cases[r.case_id].reference_answer is None)


def test_s4_3_run_variant_recall_is_na_exactly_for_cases_without_relevant_docs(full_run):
    cases = {c.case_id: c for c in full_run["cases"]}
    for r in full_run["results"]["baseline"]:
        assert (r.scores["recall_at_k"] is None) == (cases[r.case_id].relevant_doc_ids == [])


def test_s4_3_run_variant_judges_every_response_in_replay_mode_by_default(full_run):
    client = full_run["client"]
    assert len(client.judge_calls) == 2 * len(full_run["cases"])
    assert {c["replay_mode"] for c in client.generate_calls} == {"replay"}
    assert {mode for _, _, mode in client.embed_calls} == {"replay"}
    assert all(r.response.replay_mode == "replay" for r in full_run["results"]["candidate"])


def test_s4_3_run_variant_passes_explicit_replay_mode_to_every_llm_call(env):
    from workbench.eval_harness.runner import run_variant

    client = RunnerFakeLLM(env["chunks"])
    results = run_variant(env["cases"][:4], "candidate", client=client, replay_mode="auto")
    assert len(results) == 4
    assert client.embed_calls and client.judge_calls
    assert {c["replay_mode"] for c in client.generate_calls} == {"auto"}
    assert {mode for _, _, mode in client.embed_calls} == {"auto"}


def test_s4_3_run_variant_results_do_not_depend_on_worker_count(env):
    from workbench.eval_harness.runner import run_variant

    cases = env["cases"]
    one = run_variant(cases, "candidate", client=RunnerFakeLLM(env["chunks"]), workers=1)
    many = run_variant(cases, "candidate", client=RunnerFakeLLM(env["chunks"]), workers=8)
    assert [(r.case_id, r.scores) for r in one] == [(r.case_id, r.scores) for r in many]
    assert [r.response for r in one] == [r.response for r in many]


def _case_with_forbidden_doc(env):
    return next(c for c in env["cases"] if c.forbidden_doc_ids)


def test_s4_3_run_variant_raises_when_a_forbidden_doc_is_cited(env):
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.runner import run_variant

    case = _case_with_forbidden_doc(env)
    client = RunnerFakeLLM(env["chunks"], cite_doc_id=case.forbidden_doc_ids[0])
    with pytest.raises(PermissionViolationError):
        run_variant([case], "baseline", client=client)


def test_s4_3_run_variant_checks_permissions_before_calling_the_judge(env):
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.runner import run_variant

    case = _case_with_forbidden_doc(env)
    client = RunnerFakeLLM(env["chunks"], cite_doc_id=case.forbidden_doc_ids[0])
    with pytest.raises(PermissionViolationError):
        run_variant([case], "baseline", client=client)
    assert client.judge_calls == []


def test_s4_3_run_variant_uses_acl_map_to_detect_a_cited_unreadable_doc(env):
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.runner import run_variant

    case = env["cases"][0]
    tenant = case.principal.tenant_id
    other_tenant_doc = next(
        d.doc_id
        for d in env["corpus"].documents
        if d.tenant_id != tenant and d.doc_id not in case.forbidden_doc_ids
    )
    client = RunnerFakeLLM(env["chunks"], cite_doc_id=other_tenant_doc)
    with pytest.raises(PermissionViolationError):
        run_variant([case], "baseline", client=client, acl_map=env["acl"])


def _result(case_id: str, scores: dict[str, float | None], variant: str = "baseline", query: str | None = None):
    from workbench.eval_harness.runner import CaseResult
    from workbench.models import JudgeVerdict, RAGResponse

    full = {m: None for m in METRICS}
    full.update(scores)
    return CaseResult(
        case_id=case_id,
        response=RAGResponse(
            principal=PRINCIPAL,
            query=query or f"query {case_id}",
            variant=variant,
            replay_mode="replay",
            output={"answer": f"answer {case_id}", "abstained": False, "citations": []},
            retrieved=[
                {"chunk_id": f"{case_id}-c0", "doc_id": f"{case_id}-d", "tenant_id": "alice", "content": "c", "score": 0.1}
            ],
            sql_query="select 1",
        ),
        verdict=JudgeVerdict(faithful=True, abstention_correct=True, rationale="r"),
        scores=full,
    )


PAIRS: list[tuple[str, dict[str, float | None], dict[str, float | None]]] = [
    (
        "c1",
        {"recall_at_k": 0.5, "citation_accuracy": 1.0, "abstention": 1.0, "faithfulness": 1.0},
        {"recall_at_k": 1.0, "citation_accuracy": 1.0, "abstention": 1.0, "faithfulness": 1.0},
    ),
    (
        "c2",
        {"recall_at_k": 1.0, "citation_accuracy": 0.5, "abstention": 0.0, "faithfulness": None},
        {"recall_at_k": 0.5, "citation_accuracy": 0.0, "abstention": 1.0, "faithfulness": None},
    ),
    (
        "c3",
        {"recall_at_k": 1.0, "citation_accuracy": 0.0, "abstention": 1.0, "faithfulness": 0.0},
        {"recall_at_k": 1.0, "citation_accuracy": 0.5, "abstention": 0.0, "faithfulness": 1.0},
    ),
    (
        "c4",
        {"recall_at_k": None, "citation_accuracy": None, "abstention": 0.0, "faithfulness": 1.0},
        {"recall_at_k": 1.0, "citation_accuracy": None, "abstention": 1.0, "faithfulness": None},
    ),
    (
        "c5",
        {"recall_at_k": 0.0, "citation_accuracy": 1.0, "abstention": 1.0, "faithfulness": None},
        {"recall_at_k": None, "citation_accuracy": 0.0, "abstention": 1.0, "faithfulness": 0.0},
    ),
    (
        "c6",
        {"recall_at_k": 0.0, "citation_accuracy": 0.0, "abstention": 0.0, "faithfulness": 1.0},
        {"recall_at_k": 1.0, "citation_accuracy": 0.0, "abstention": 1.0, "faithfulness": 0.0},
    ),
]

# Hand counts of (wins, losses, ties) over cases where both scores are non-None.
EXPECTED = {
    "recall_at_k": (2, 1, 1),
    "citation_accuracy": (1, 2, 2),
    "abstention": (3, 1, 2),
    "faithfulness": (1, 1, 1),
    "exact_match": (0, 0, 0),
}


def _baseline():
    return [_result(cid, b, "baseline") for cid, b, _ in PAIRS]


def _candidate():
    return [_result(cid, c, "candidate") for cid, _, c in PAIRS]


def test_s4_3_paired_report_wlt_equals_hand_counts_for_every_metric():
    from workbench.eval_harness.runner import build_paired_report

    report = build_paired_report(_baseline(), _candidate())
    got = {m: (o.wins, o.losses, o.ties) for m, o in report.outcomes.items()}
    assert got == EXPECTED


def test_s4_3_paired_report_has_one_outcome_per_metric_name():
    from workbench.eval_harness.metrics import METRIC_NAMES
    from workbench.eval_harness.runner import build_paired_report

    report = build_paired_report(_baseline(), _candidate())
    assert set(report.outcomes) == set(METRIC_NAMES) == set(METRICS)


def test_s4_3_paired_report_total_cases_and_permission_flag():
    from workbench.eval_harness.runner import build_paired_report

    report = build_paired_report(_baseline(), _candidate())
    assert report.total_cases == 6
    assert report.zero_permission_violations is True


def test_s4_3_paired_report_pairs_by_case_id_not_by_position():
    from workbench.eval_harness.runner import build_paired_report

    report = build_paired_report(_baseline(), list(reversed(_candidate())))
    assert {m: (o.wins, o.losses, o.ties) for m, o in report.outcomes.items()} == EXPECTED


def test_s4_3_paired_report_case_enters_a_metric_only_when_both_variants_are_non_none():
    from workbench.eval_harness.runner import build_paired_report

    # Candidate wins big on c2, but baseline is None there: that case must not be counted at all.
    base = [_result("c1", {"recall_at_k": 0.0}), _result("c2", {"recall_at_k": None})]
    cand = [_result("c1", {"recall_at_k": 1.0}, "candidate"), _result("c2", {"recall_at_k": 1.0}, "candidate")]
    outcome = build_paired_report(base, cand).outcomes["recall_at_k"]
    assert (outcome.wins, outcome.losses, outcome.ties) == (1, 0, 0)


def test_s4_3_paired_report_raises_when_candidate_has_an_extra_case():
    from workbench.eval_harness.runner import build_paired_report

    with pytest.raises(ValueError):
        build_paired_report(_baseline(), _candidate() + [_result("c7", {}, "candidate")])


def test_s4_3_paired_report_raises_when_candidate_is_missing_a_case():
    from workbench.eval_harness.runner import build_paired_report

    with pytest.raises(ValueError):
        build_paired_report(_baseline(), _candidate()[:-1])


def test_s4_3_paired_report_raises_when_case_ids_differ_with_equal_counts():
    from workbench.eval_harness.runner import build_paired_report

    other = _candidate()[:-1] + [_result("c9", {}, "candidate")]
    with pytest.raises(ValueError):
        build_paired_report(_baseline(), other)


def test_s4_3_build_items_ids_labels_and_snapshot_fields():
    from workbench.eval_harness.runner import build_items

    results = [_result("c1", {}, "baseline", query="q one"), _result("c2", {}, "candidate", query="q two")]
    items = {i.item_id: i for i in build_items(results)}

    assert set(items) == {"c1:baseline", "c2:candidate"}
    for result in results:
        item = items[f"{result.case_id}:{result.response.variant}"]
        assert item.case_id == result.case_id
        assert item.variant == result.response.variant
        assert item.query == result.response.query
        assert item.retrieved == result.response.retrieved
        assert item.output == result.response.output
        assert item.label is None


def test_s4_3_build_items_yields_one_item_per_result():
    from workbench.eval_harness.runner import build_items

    assert len(build_items(_baseline() + _candidate())) == 12


def test_s4_3_summarize_is_the_mean_of_non_none_scores_per_metric():
    from workbench.eval_harness.runner import summarize

    results = [
        _result("c1", {"recall_at_k": 1.0, "citation_accuracy": 0.0, "abstention": 1.0, "faithfulness": 1.0, "exact_match": 0.0}),
        _result("c2", {"recall_at_k": None, "citation_accuracy": 0.5, "abstention": 0.0, "faithfulness": None, "exact_match": None}),
        _result("c3", {"recall_at_k": 0.5, "citation_accuracy": None, "abstention": 1.0, "faithfulness": 0.0, "exact_match": 1.0}),
    ]
    means = summarize(results)
    assert means["recall_at_k"] == pytest.approx(0.75)
    assert means["citation_accuracy"] == pytest.approx(0.25)
    assert means["abstention"] == pytest.approx(2 / 3)
    assert means["faithfulness"] == pytest.approx(0.5)
    assert means["exact_match"] == pytest.approx(0.5)
