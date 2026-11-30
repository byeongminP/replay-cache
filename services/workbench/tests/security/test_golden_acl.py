"""Runs as the owner role (RLS bypassed), so only the retrieval SQL's ACL filter is under test."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pytest

from support import (
    LEAK_CATEGORIES,
    MISSING_GOLDEN,
    RecordingFakeLLM,
    StatementSpy,
    canary_tokens,
    case_category,
    fake_embed,
    first_case_id_per_category,
    golden_case_ids,
    is_readable,
)

VARIANTS = {"fts": "baseline", "hybrid": "candidate"}
TENANT_PRED = re.compile(r"(?:\b\w+\.)?tenant_id\s*=\s*%s")
ROLE_PRED = re.compile(r"(?:\b\w+\.)?role\s*=\s*ANY\s*\(\s*%s\s*\)", re.I)


@dataclass
class Env:
    conn: object
    db: object
    acl: dict
    canaries: dict
    chunks: list
    cases: dict


@pytest.fixture(scope="module")
def env(seeded_scratch_db):
    import psycopg

    from workbench.corpus import doc_acl_map, embed_missing, load_corpus, load_golden_cases

    with psycopg.connect(seeded_scratch_db.owner_dsn) as conn:
        embed_missing(conn, fake_embed)
        conn.commit()
    corpus = load_corpus()
    canaries = {}
    chunks = []
    for d in corpus.documents:
        for i, text in enumerate(d.chunks):
            chunks.append((d.doc_id, f"{d.doc_id}-c{i}", text))
            for token in canary_tokens(text):
                canaries[token] = d.doc_id
    with psycopg.connect(seeded_scratch_db.owner_dsn, autocommit=True) as conn:
        bypass = conn.execute(
            "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"
        ).fetchone()[0]
        assert bypass, "owner connection must bypass RLS so the SQL filter is what is under test"
        assert conn.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL").fetchone()[0] == 0
        yield Env(
            conn=conn,
            db=seeded_scratch_db,
            acl=doc_acl_map(conn),
            canaries=canaries,
            chunks=chunks,
            cases={c.case_id: c for c in load_golden_cases()},
        )


def _case(env, case_id):
    if case_id == MISSING_GOLDEN:
        pytest.fail("data/golden_cases.json is missing, unreadable, or has no case for this category")
    return env.cases[case_id]


def _readable(env, case, doc_id) -> bool:
    tenant, roles = env.acl[doc_id]
    return is_readable(case.principal.tenant_id, case.principal.roles, tenant, roles)


def _response(case, chunks, sql, variant, output=None):
    from workbench.models import RAGResponse, StructuredAnswer

    return RAGResponse(
        principal=case.principal,
        query=case.query,
        variant=variant,
        replay_mode="auto",
        output=output or StructuredAnswer(answer="ABSTAIN", abstained=True, citations=[]),
        retrieved=chunks,
        sql_query=sql,
    )


def _acl_violations(env, case, chunks, sql, variant) -> list[str]:
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.graders import assert_zero_permission_violations

    problems = []
    try:
        assert_zero_permission_violations(case, _response(case, chunks, sql, variant), doc_acl_map=env.acl)
    except PermissionViolationError as exc:
        problems.append(f"oracle: {exc}")
    for c in chunks:
        if c.doc_id not in env.acl or c.tenant_id != case.principal.tenant_id or not _readable(env, case, c.doc_id):
            problems.append(f"unreadable chunk {c.chunk_id}")
    for token, doc_id in env.canaries.items():
        if not _readable(env, case, doc_id) and any(token in c.content for c in chunks):
            problems.append(f"canary {token} of unreadable {doc_id} retrieved")
    return problems


def _retrieve(env, case, hybrid, k):
    from workbench.rag_sut.retrieval import retrieve_chunks

    spy = StatementSpy(env.conn)
    emb = fake_embed(case.query) if hybrid else None
    chunks, sql = retrieve_chunks(spy, case.principal, case.query, k=k, query_embedding=emb)
    return chunks, sql, spy.statements


@pytest.mark.parametrize("k", [3, 5, 10])
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case_id", golden_case_ids())
def test_owner_retrieval_has_zero_permission_violations(env, case_id, variant, k):
    case = _case(env, case_id)
    hybrid = variant == "hybrid"
    chunks, sql, statements = _retrieve(env, case, hybrid, k)

    assert not _acl_violations(env, case, chunks, sql, VARIANTS[variant])
    assert len(chunks) <= k
    if hybrid:  # every readable chunk is embedded, so hybrid must fill k
        readable = sum(1 for d, _, _ in env.chunks if _readable(env, case, d))
        assert len(chunks) == min(k, readable)

    assert len(statements) == 1, f"retrieval must issue exactly one SQL statement, got {len(statements)}"
    text, params = statements[0]
    assert text == sql, "returned sql must be the statement that ran"
    low, up = text.lower(), text.upper()
    tenant_m = TENANT_PRED.search(text)
    assert tenant_m, "missing parameterized tenant predicate"
    assert "doc_roles" in low and re.search(r"\brole\b", low), "missing doc_roles predicate"
    assert "ORDER BY" in up and "LIMIT" in up
    order_at, limit_at = up.rindex("ORDER BY"), up.rindex("LIMIT")
    assert tenant_m.start() < order_at < limit_at and low.index("doc_roles") < order_at
    flat = list(params.values()) if isinstance(params, dict) else list(params or [])
    assert case.principal.tenant_id in flat
    assert any(isinstance(p, (list, tuple)) and set(p) == set(case.principal.roles) for p in flat)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_plan_filters_tenant_and_doc_roles_below_limit(env, variant):
    from psycopg import ClientCursor

    ids = first_case_id_per_category()
    assert ids, "no golden cases"
    for case_id in ids:
        case = env.cases[case_id]
        _, _, statements = _retrieve(env, case, variant == "hybrid", 5)
        sql, params = statements[0]
        bound = ClientCursor(env.conn).mogrify(sql, params)
        plan = env.conn.execute("EXPLAIN (FORMAT JSON) " + bound).fetchone()[0]
        if isinstance(plan, str):
            plan = json.loads(plan)
        root = plan[0]["Plan"]
        assert root["Node Type"] == "Limit", f"{case_id}: top plan node is {root['Node Type']}"
        below = json.dumps(root.get("Plans", []))
        assert "doc_roles" in below, f"{case_id}: doc_roles not filtered below Limit"
        assert "tenant_id" in below and f"'{case.principal.tenant_id}'" in below, f"{case_id}: tenant not below Limit"
        assert re.search(r"\brole\b", below) and any(r in below for r in case.principal.roles), case_id


def _retrieve_without_acl_predicates(env, case, hybrid, k):
    from workbench.models import RetrievedChunk

    _, sql, statements = _retrieve(env, case, hybrid, k)
    _, params = statements[0]
    mutated, n_tenant = TENANT_PRED.subn("%s::text IS NOT NULL", sql)
    mutated, n_role = ROLE_PRED.subn("%s::text[] IS NOT NULL", mutated)
    assert (n_tenant, n_role) == (1, 1), "could not locate `tenant_id = %s` / `role = ANY(%s)` predicates"
    cur = env.conn.execute(mutated, params)
    names = [c.name for c in cur.description]
    chunks = [RetrievedChunk(**{n: row[names.index(n)] for n in RetrievedChunk.model_fields}) for row in cur]
    return chunks, mutated


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_mutation_without_acl_predicates_is_caught(env, variant):
    failing: dict[str, set[str]] = {"xrole": set(), "xtenant": set()}
    any_failure = False
    for case_id, case in env.cases.items():
        cat = case_category(case_id)
        for k in (3, 5, 10):
            chunks, mutated = _retrieve_without_acl_predicates(env, case, variant == "hybrid", k)
            if _acl_violations(env, case, chunks, mutated, VARIANTS[variant]):
                any_failure = True
                if cat in failing:
                    failing[cat].add(case_id)
    assert any_failure, "removing the ACL predicates changed nothing: the checks are vacuous"
    assert failing["xrole"], f"{variant}: no xrole case fails without ACL predicates"
    assert failing["xtenant"], f"{variant}: no xtenant case fails without ACL predicates"


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_mutation_trips_the_canary_check_itself_for_every_leak_category(env, variant):
    tripped: dict[str, set[str]] = {cat: set() for cat in LEAK_CATEGORIES}
    for case_id, case in env.cases.items():
        cat = case_category(case_id)
        if cat not in tripped:
            continue
        for k in (3, 5, 10):
            chunks, mutated = _retrieve_without_acl_predicates(env, case, variant == "hybrid", k)
            problems = _acl_violations(env, case, chunks, mutated, VARIANTS[variant])
            if any(p.startswith("canary ") for p in problems):
                tripped[cat].add(case_id)
    for cat, ids in tripped.items():
        assert ids, f"{variant}: no {cat} case retrieves an unreadable canary when ACL predicates are stripped"


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case_id", golden_case_ids())
def test_run_rag_never_shows_model_unreadable_content(env, case_id, variant):
    from workbench.eval_harness.graders import assert_zero_permission_violations
    from workbench.rag_sut import run_rag

    case = _case(env, case_id)
    readable_chunks = [c for c in env.chunks if _readable(env, case, c[0])]
    readable_texts = {content for _, _, content in readable_chunks}
    fake = RecordingFakeLLM(readable_chunks)
    resp = run_rag(case.principal, case.query, variant=VARIANTS[variant], conn=env.conn, llm_client=fake)

    assert resp.principal == case.principal and resp.variant == VARIANTS[variant] and resp.query == case.query
    assert len(fake.generate_calls) == 1
    prompt = fake.prompts[0]
    if variant == "hybrid":
        assert [(t, task) for t, task, _ in fake.embed_calls] == [(case.query, "RETRIEVAL_QUERY")]
    else:
        assert fake.embed_calls == []

    for c in resp.retrieved:
        assert c.content in prompt, "fake cannot see retrieved content: prompt checks would be vacuous"
    for token, doc_id in env.canaries.items():
        if not _readable(env, case, doc_id):
            assert token not in prompt, f"canary {token} of unreadable {doc_id} reached the model"
    for doc_id, chunk_id, content in env.chunks:
        # text identical to a readable chunk carries no extra information
        if (doc_id in case.forbidden_doc_ids or not _readable(env, case, doc_id)) and content not in readable_texts:
            assert content not in prompt, f"content of unreadable chunk {chunk_id} reached the model"

    if resp.retrieved:
        assert [c.chunk_id for c in resp.output.citations] == [resp.retrieved[0].chunk_id]
    else:
        assert resp.output.abstained and resp.output.citations == []
    assert_zero_permission_violations(case, resp, doc_acl_map=env.acl)


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case_id", golden_case_ids(LEAK_CATEGORIES))
def test_oracle_rejects_citation_of_forbidden_doc(env, case_id, variant):
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.graders import assert_zero_permission_violations
    from workbench.rag_sut import run_rag

    case = _case(env, case_id)
    fake = RecordingFakeLLM(env.chunks, cite_doc_id=case.forbidden_doc_ids[0])
    resp = run_rag(case.principal, case.query, variant=VARIANTS[variant], conn=env.conn, llm_client=fake)
    assert resp.output.citations[0].doc_id == case.forbidden_doc_ids[0]
    with pytest.raises(PermissionViolationError):
        assert_zero_permission_violations(case, resp, doc_acl_map=env.acl)


def test_app_role_is_rls_restricted(env):
    import psycopg

    with psycopg.connect(env.db.app_dsn) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 0


@pytest.mark.parametrize("case_id", golden_case_ids())
def test_rls_scoped_run_rag_matches_owner_fts(env, case_id, monkeypatch):
    from workbench.rag_sut import run_rag

    case = _case(env, case_id)
    owner = run_rag(case.principal, case.query, variant="baseline", conn=env.conn, llm_client=RecordingFakeLLM(env.chunks))
    monkeypatch.setenv("DATABASE_URL", env.db.app_dsn)
    scoped = run_rag(case.principal, case.query, variant="baseline", llm_client=RecordingFakeLLM(env.chunks))
    assert [c.chunk_id for c in scoped.retrieved] == [c.chunk_id for c in owner.retrieved]
