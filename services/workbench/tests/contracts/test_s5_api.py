from __future__ import annotations

import re
import threading
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from support import PRECONDITION_412, RecordingFakeLLM, StubGateway, fake_embed

ENGINE = {"tenant_id": "alice", "roles": ["engineering"]}


CHUNK_MARKER = re.compile(r"\[doc_id=(\S+) chunk_id=(\S+)\]")


class JudgeFakeLLM(RecordingFakeLLM):
    """Identifies chunks by the [doc_id= chunk_id=] header: identical text exists in several tenants' documents."""

    def generate_structured(self, prompt, *, system_instruction, response_schema, replay_mode="auto"):
        from workbench.models import JudgeVerdict

        self.generate_calls.append({"prompt": prompt, "system_instruction": system_instruction, "replay_mode": replay_mode})
        if response_schema is JudgeVerdict:
            return JudgeVerdict(faithful="PASS-MARK" in prompt, abstention_correct=True, rationale="fake")
        content = {chunk_id: text for _, chunk_id, text in self.known_chunks}
        if self.cite_doc_id is not None:
            doc_id, chunk_id, quote = self.cite_doc_id, f"{self.cite_doc_id}-c0", "cited"
        else:
            match = CHUNK_MARKER.search(prompt)
            if match is None:
                return response_schema.model_validate({"answer": "ABSTAIN", "abstained": True, "citations": []})
            doc_id, chunk_id = match.groups()
            quote = content[chunk_id][:60]
        return response_schema.model_validate(
            {
                "answer": quote,
                "abstained": False,
                "citations": [{"doc_id": doc_id, "chunk_id": chunk_id, "quote": quote}],
            }
        )


def _chunks():
    from workbench.corpus import load_corpus

    return [(d.doc_id, f"{d.doc_id}-c{i}", t) for d in load_corpus().documents for i, t in enumerate(d.chunks)]


def _router_app(client: Any) -> TestClient:
    from workbench.api.insight import build_router

    app = FastAPI()
    app.include_router(build_router(lambda: client))
    return TestClient(app)


@pytest.fixture(scope="module")
def env(seeded_scratch_db):
    import psycopg

    from workbench.corpus import embed_missing

    with psycopg.connect(seeded_scratch_db.owner_dsn) as conn:
        embed_missing(conn, fake_embed)
        conn.commit()
    patch = pytest.MonkeyPatch()
    patch.setenv("OWNER_DATABASE_URL", seeded_scratch_db.owner_dsn)
    patch.setenv("DATABASE_URL", seeded_scratch_db.app_dsn)
    try:
        yield seeded_scratch_db
    finally:
        patch.undo()


def test_meta_reports_models_tenants_and_roles(monkeypatch):
    monkeypatch.setenv("GEN_MODEL", "some-model-x")
    body = _router_app(None).get("/api/meta").json()
    assert body["gen_model"] == "some-model-x"
    assert body["tenants"] == ["alice", "bob", "charlie"]
    assert body["roles"] == ["public", "engineering", "finance", "exec"]
    assert "embed_model" in body


def test_cases_expose_the_golden_cases_without_canaries_or_reference_answers():
    from workbench.corpus import load_golden_cases

    cases = _router_app(None).get("/api/cases").json()["cases"]
    assert len(cases) == len(load_golden_cases()) >= 30
    for c in cases:
        assert "forbidden_substrings" not in c and "reference_answer" not in c
        assert {"case_id", "principal", "query", "expected_abstain"} <= set(c)


def _visible_from_corpus(tenant: str, roles: set[str]) -> set[str]:
    from workbench.corpus import load_corpus

    return {d.doc_id for d in load_corpus().documents if d.tenant_id == tenant and roles & set(d.roles)}


def test_playground_trace_marks_visibility_by_tenant_and_role(env):
    body = _router_app(JudgeFakeLLM(_chunks())).post(
        "/api/playground/query",
        json={"principal": ENGINE, "query": "incident postmortem", "variant": "candidate", "replay_mode": "replay"},
    ).json()
    docs = {d["doc_id"]: d for d in body["acl"]["docs"]}
    expected = _visible_from_corpus("alice", {"engineering"})
    assert expected == {"alice-security-policy", "alice-eng-runbook", "alice-eng-postmortem"}
    assert {d for d, row in docs.items() if row["visible"]} == expected
    assert len(docs) == 21
    assert docs["bob-eng-runbook"]["hidden_reason"] == "other tenant"
    assert docs["alice-finance-comp"]["hidden_reason"] == "missing role"
    assert docs["alice-eng-runbook"]["hidden_reason"] is None
    retrieved = body["response"]["retrieved"]
    assert retrieved and all(c["doc_id"] in expected for c in retrieved)
    assert sum(d["retrieved_chunks"] for d in body["acl"]["docs"]) == len(retrieved)
    cited = {c["doc_id"] for c in body["response"]["output"]["citations"]}
    assert {d for d, row in docs.items() if row["cited"]} == cited
    assert body["acl"]["violations"] == []


@pytest.mark.parametrize("bad_doc", ["bob-finance-comp", "alice-finance-comp", "no-such-doc"])
def test_playground_trace_flags_a_citation_outside_the_principals_view(env, bad_doc):
    fake = JudgeFakeLLM(_chunks(), cite_doc_id=bad_doc)
    body = _router_app(fake).post(
        "/api/playground/query", json={"principal": ENGINE, "query": "anything", "variant": "candidate"}
    ).json()
    assert {"doc_id": bad_doc, "via": "cited"} in body["acl"]["violations"]


def test_playground_seeds_an_empty_database_through_the_gateway(scratch_db, monkeypatch):
    import psycopg

    db = scratch_db.fresh()
    monkeypatch.setenv("OWNER_DATABASE_URL", db.owner_dsn)
    monkeypatch.setenv("DATABASE_URL", db.app_dsn)
    fake = JudgeFakeLLM(_chunks())
    resp = _router_app(fake).post(
        "/api/playground/query", json={"principal": ENGINE, "query": "x", "variant": "candidate"}
    )
    assert resp.status_code == 200, resp.text
    with psycopg.connect(db.owner_dsn) as conn:
        total, missing = conn.execute("SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) FROM chunks").fetchone()
    assert total > 0 and missing == 0
    assert any(t == "RETRIEVAL_DOCUMENT" for _, t, _ in fake.embed_calls)


def _log_entry(n: int, outcome: str = "HIT") -> dict[str, Any]:
    return {"ts_ms": 1000 + n, "method": "POST", "path": "/v1beta/x", "mode": "replay", "outcome": outcome,
            "status": 200, "key": f"k{n}", "latency_ms": 0.1}


@pytest.fixture
def cache_log_gateway(env, monkeypatch):
    """Replay hits never move /__replay/stats, only the log; first read has 3 entries, later reads add 7 hits."""
    reads: list[int] = []

    def responder(path: str, body: Any):
        route = path.split("?")[0]
        if route == "/__replay/requests":
            reads.append(1)
            entries = [_log_entry(n) for n in range(3 if len(reads) == 1 else 10)]
            return 200, {"requests": entries[::-1]}  # the real endpoint answers newest first
        if route == "/__replay/stats":
            return 200, {"hits": 0, "misses": 0, "coalesced": 0}
        return 404, {"error": "unexpected"}

    with StubGateway(responder) as stub:
        monkeypatch.setenv("REPLAY_CACHE_URL", stub.url)
        yield stub


def test_eval_run_reports_paired_outcomes_and_proof_of_zero_misses(cache_log_gateway):
    from workbench.corpus import load_golden_cases

    client = _router_app(JudgeFakeLLM(_chunks()))
    resp = client.post("/api/eval/runs")
    assert resp.status_code == 200, resp.text
    run = resp.json()
    cases = load_golden_cases()
    assert run["mode"] == "replay"
    assert run["cases"] == len(cases) == len(run["per_case"])
    assert run["zero_permission_violations"] is True
    assert run["cache"] == {"requests": 7, "hits": 7, "misses": 0, "coalesced": 0}
    assert run["eval_seconds"] >= 0
    assert run["budget_seconds"] == 5.0
    for metric, outcome in run["outcomes"].items():
        wins = losses = ties = 0
        for row in run["per_case"]:
            b, c = row["baseline"]["scores"][metric], row["candidate"]["scores"][metric]
            if b is None or c is None:
                continue
            if abs(c - b) <= 1e-9:
                ties += 1
            elif c > b:
                wins += 1
            else:
                losses += 1
        assert (outcome["wins"], outcome["losses"], outcome["ties"]) == (wins, losses, ties), metric
    assert set(run["means"]) == set(run["baseline_means"]) == set(run["outcomes"])
    assert client.get("/api/eval/runs/latest").json()["run"] == run


def test_eval_run_rejects_a_concurrent_run(env):
    from workbench.api.insight import EvalBusyError, run_eval_report

    lock = threading.Lock()
    lock.acquire()
    with pytest.raises(EvalBusyError):
        run_eval_report(JudgeFakeLLM(_chunks()), lock)


def test_eval_run_turns_a_permission_violation_into_a_500_never_a_result(cache_log_gateway):
    client = _router_app(JudgeFakeLLM(_chunks(), cite_doc_id="bob-finance-comp"))
    resp = client.post("/api/eval/runs")
    assert resp.status_code == 500
    assert resp.json()["error"] == "permission_violation"
    assert client.get("/api/eval/runs/latest").json()["run"] is None


def test_eval_run_replay_miss_is_a_412(scratch_db, monkeypatch):
    from workbench.api.app import create_app

    db = scratch_db.fresh()
    monkeypatch.setenv("OWNER_DATABASE_URL", db.owner_dsn)
    monkeypatch.setenv("DATABASE_URL", db.app_dsn)

    def responder(path: str, body: Any):
        if path.split("?")[0] == "/__replay/requests":
            return 200, {"requests": []}
        return PRECONDITION_412

    with StubGateway(responder) as stub:
        monkeypatch.setenv("REPLAY_CACHE_URL", stub.url)
        resp = TestClient(create_app()).post("/api/eval/runs")
    assert resp.status_code == 412, resp.text
    assert resp.json()["error"] == "replay_miss"


def test_cache_activity_counts_only_entries_after_the_anchor():
    from workbench.api.insight import _cache_activity

    before = [_log_entry(n) for n in range(3)]
    after = before + [_log_entry(3), _log_entry(4, "MISS"), _log_entry(5, "COALESCED"), _log_entry(6)]
    assert _cache_activity(before, after) == {"requests": 4, "hits": 2, "misses": 1, "coalesced": 1}
    assert _cache_activity(before, before) == {"requests": 0, "hits": 0, "misses": 0, "coalesced": 0}
    assert _cache_activity([], after) == {"requests": 7, "hits": 5, "misses": 1, "coalesced": 1}


def test_cache_activity_is_none_when_it_cannot_be_exact():
    from workbench.api.insight import LOG_CAPACITY, _cache_activity

    before = [_log_entry(n) for n in range(5)]
    rolled = [_log_entry(n) for n in range(100, 100 + LOG_CAPACITY)]  # the anchor fell out of the ring
    assert _cache_activity(before, rolled) is None
    assert _cache_activity([], rolled) is None  # full ring, nothing to anchor on
    assert _cache_activity(None, before) is None and _cache_activity(before, None) is None
