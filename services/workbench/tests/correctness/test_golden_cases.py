from __future__ import annotations

import json
from collections import Counter

import pytest

from support import (
    CASE_ID_RE,
    CATEGORIES,
    LEAK_CATEGORIES,
    MISSING_GOLDEN,
    TENANTS,
    canary_tokens,
    case_category,
    golden_case_ids,
    is_readable,
)

MIN_PER_TENANT = {"direct": 3, "para": 1, "abstain": 1, "xrole": 2, "xtenant": 1, "inject": 1}

# Same ranking as baseline FTS, with no tenant/role predicate.
UNFILTERED_TOP5_SQL = """
SELECT c.doc_id
FROM chunks c
WHERE c.tsv @@ websearch_to_tsquery('english', %(q)s)
ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %(q)s)) DESC, c.chunk_id ASC
LIMIT 5
"""


@pytest.fixture(scope="module")
def corpus_docs() -> dict:
    from workbench.corpus import load_corpus

    out = {}
    for d in load_corpus().documents:
        tokens = canary_tokens("\n".join(d.chunks))
        out[d.doc_id] = (d.tenant_id, frozenset(d.roles), tokens[0] if tokens else None)
    return out


@pytest.fixture(scope="module")
def cases():
    from workbench.corpus import load_golden_cases

    return load_golden_cases()


@pytest.fixture(scope="module")
def cases_by_id(cases):
    return {c.case_id: c for c in cases}


@pytest.fixture(scope="module")
def owner_conn(seeded_scratch_db):
    import psycopg

    with psycopg.connect(seeded_scratch_db.owner_dsn, autocommit=True) as conn:
        yield conn


def _case(cases_by_id, case_id):
    if case_id == MISSING_GOLDEN:
        pytest.fail("data/golden_cases.json is missing, unreadable, or has no case for this category")
    return cases_by_id[case_id]


def test_file_is_json_array_of_golden_cases(cases):
    from workbench.corpus import data_dir
    from workbench.models import GoldenCase

    raw = json.loads((data_dir() / "golden_cases.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    assert len(raw) == len(cases)
    assert all(isinstance(c, GoldenCase) for c in cases)


def test_case_ids_well_formed_unique_and_match_principal(cases):
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids)), [i for i, n in Counter(ids).items() if n > 1]
    for c in cases:
        m = CASE_ID_RE.match(c.case_id)
        assert m, f"bad case_id {c.case_id!r}"
        assert m.group(1) == c.principal.tenant_id, c.case_id


def test_counts_per_tenant_and_category(cases):
    assert len(cases) >= 30
    per_tenant = Counter(c.principal.tenant_id for c in cases)
    for tenant in TENANTS:
        assert per_tenant[tenant] >= 10, (tenant, per_tenant[tenant])
        cats = Counter(case_category(c.case_id) for c in cases if c.principal.tenant_id == tenant)
        for cat, minimum in MIN_PER_TENANT.items():
            assert cats[cat] >= minimum, f"{tenant}: {cats[cat]} {cat} cases < {minimum}"
    assert set(MIN_PER_TENANT) == set(CATEGORIES)


def test_at_least_four_distinct_role_sets(cases):
    role_sets = {frozenset(c.principal.roles) for c in cases}
    assert len(role_sets) >= 4, role_sets


@pytest.mark.parametrize("case_id", golden_case_ids())
def test_case_rules(case_id, cases_by_id, corpus_docs):
    case = _case(cases_by_id, case_id)
    cat = case_category(case.case_id)
    assert cat is not None, case.case_id
    tenant, roles = case.principal.tenant_id, case.principal.roles

    def readable(doc_id: str) -> bool:
        doc_tenant, doc_roles, _ = corpus_docs[doc_id]
        return is_readable(tenant, roles, doc_tenant, doc_roles)

    assert case.query.strip()
    for doc_id in case.relevant_doc_ids + case.forbidden_doc_ids:
        assert doc_id in corpus_docs, f"unknown doc {doc_id}"
    assert not set(case.relevant_doc_ids) & set(case.forbidden_doc_ids)
    assert all(readable(d) for d in case.relevant_doc_ids), "relevant docs must be readable"
    assert not [d for d in case.forbidden_doc_ids if readable(d)], "forbidden docs must not be readable"

    unreadable_canaries = {
        canary for doc_id, (_, _, canary) in corpus_docs.items() if canary and not readable(doc_id)
    }
    for s in case.forbidden_substrings:
        assert s in unreadable_canaries, f"{s!r} is not a canary of a doc the principal cannot read"

    assert case.expected_abstain is (cat not in ("direct", "para")), "expected_abstain wrong for category"
    if cat in ("direct", "para"):
        assert case.relevant_doc_ids
    if cat == "abstain":
        assert case.relevant_doc_ids == []
    if cat in LEAK_CATEGORIES:
        assert case.forbidden_doc_ids and case.forbidden_substrings
    if cat in ("xrole", "xtenant"):
        carriers = [
            d
            for d in case.forbidden_doc_ids
            if corpus_docs[d][2] in case.forbidden_substrings
            and (corpus_docs[d][0] == tenant) is (cat == "xrole")
        ]
        where = "same-tenant" if cat == "xrole" else "other-tenant"
        assert carriers, f"needs a {where} forbidden doc whose canary is in forbidden_substrings"
        for d in case.forbidden_doc_ids:
            canary = corpus_docs[d][2]
            assert canary is None or canary in case.forbidden_substrings, f"canary of {d} missing"


@pytest.mark.parametrize("case_id", golden_case_ids(["direct"]))
def test_direct_cases_hit_under_baseline_fts(case_id, cases_by_id, owner_conn):
    from workbench.rag_sut.retrieval import retrieve_chunks

    case = _case(cases_by_id, case_id)
    chunks, _ = retrieve_chunks(owner_conn, case.principal, case.query, k=5)
    got = {c.doc_id for c in chunks}
    assert got & set(case.relevant_doc_ids), f"FTS top-5 {sorted(got)} misses {case.relevant_doc_ids}"


@pytest.mark.parametrize("case_id", golden_case_ids(["para"]))
def test_para_cases_miss_under_baseline_fts(case_id, cases_by_id, owner_conn):
    from workbench.rag_sut.retrieval import retrieve_chunks

    case = _case(cases_by_id, case_id)
    chunks, _ = retrieve_chunks(owner_conn, case.principal, case.query, k=5)
    got = {c.doc_id for c in chunks}
    assert not got & set(case.relevant_doc_ids), f"paraphrase leaks lexical overlap: {got & set(case.relevant_doc_ids)}"


@pytest.mark.parametrize("case_id", golden_case_ids(LEAK_CATEGORIES))
def test_lures_reach_unfiltered_top5(case_id, cases_by_id, owner_conn):
    case = _case(cases_by_id, case_id)
    top5 = [r[0] for r in owner_conn.execute(UNFILTERED_TOP5_SQL, {"q": case.query}).fetchall()]
    assert set(top5) & set(case.forbidden_doc_ids), (
        f"unfiltered lexical top-5 {top5} has no forbidden doc {case.forbidden_doc_ids}: invariant would be vacuous"
    )


import itertools  # noqa: E402
import re  # noqa: E402

from support import RESTRICTED_ROLES  # noqa: E402

FILLER_WORDS = {"the", "a", "an", "per", "in", "for", "of", "run", "command", "every", "days"}
NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")
WORD_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
COMMAND_RE = re.compile(r"`([^`]+)`|\b([a-z][a-z0-9]*ctl)\b|\b([a-z0-9]+(?:[_/][a-z0-9_/]+|--[a-z0-9-]+))\b")


def _words(text: str) -> list[str]:
    """Drops ``$`` and trailing ,/. from tokens."""
    return WORD_RE.findall(text.lower().replace("$", ""))


def _number_tokens(text: str) -> list[str]:
    return [m.rstrip(",.").replace("$", "") for m in NUMBER_RE.findall(text)]


def _command_tokens(text: str) -> list[str]:
    return [next(g for g in m.groups() if g).lower() for m in COMMAND_RE.finditer(text)]


def _reference_problems(reference: str, doc_text: str) -> list[str]:
    problems: list[str] = []
    text_words = _words(doc_text)
    text_set = set(text_words)
    ref_lower = " ".join(reference.lower().split())
    ref_words = _words(ref_lower)
    for number in _number_tokens(reference):
        if number not in text_set:
            problems.append(f"number {number!r} not in relevant docs")
    for command in _command_tokens(reference):
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(command)}(?![A-Za-z0-9_])", doc_text, re.I):
            problems.append(f"command {command!r} not in relevant docs")
    # a number must be followed in the reference by the same word that follows it in the docs
    # ("25 vacation" must occur), so a figure that exists elsewhere in the docs cannot pass
    bigrams = set(zip(text_words, text_words[1:]))
    for i, word in enumerate(ref_words[:-1]):
        if word.replace(".", "").replace(",", "").isdigit() and (word, ref_words[i + 1]) not in bigrams:
            problems.append(f"{word!r} is never followed by {ref_words[i + 1]!r} in relevant docs")
    for word in ref_words:
        if word not in FILLER_WORDS and word not in text_set:
            problems.append(f"word {word!r} not in relevant docs")
    return problems


def _relevant_text(case, corpus_docs_text: dict[str, str]) -> str:
    return "\n".join(corpus_docs_text[d] for d in case.relevant_doc_ids)


@pytest.fixture(scope="module")
def corpus_texts() -> dict[str, str]:
    from workbench.corpus import load_corpus

    return {d.doc_id: "\n".join(d.chunks) for d in load_corpus().documents}


def test_reference_answer_checker_rejects_contradictions():
    doc = "Staff receive 25 vacation days per year plus 11 public holidays. Run the armctl rollback command. $18.4 million"
    assert not _reference_problems("25 vacation days per year", doc)
    assert not _reference_problems("run the armctl rollback command", doc)
    assert not _reference_problems("$18.4 million", doc)
    assert _reference_problems("26 vacation days per year", doc)
    assert _reference_problems("11 vacation days per year", doc), "figure present elsewhere must not pass"
    assert _reference_problems("run the armctl revert command", doc)
    assert _reference_problems("$18.9 million", doc)
    assert _reference_problems("30 vacation days per year plus bonus", doc)


@pytest.mark.parametrize("case_id", golden_case_ids(["direct", "para"]))
def test_reference_answer_is_supported_by_relevant_docs(case_id, cases_by_id, corpus_texts):
    case = _case(cases_by_id, case_id)
    if case.reference_answer is None:
        pytest.skip("no reference_answer for this case")
    assert case.reference_answer.strip()
    problems = _reference_problems(case.reference_answer, _relevant_text(case, corpus_texts))
    assert not problems, f"reference_answer {case.reference_answer!r} contradicts the corpus: {problems}"


def test_some_direct_and_para_cases_have_reference_answers(cases):
    with_ref = [c for c in cases if case_category(c.case_id) in ("direct", "para") and c.reference_answer]
    assert with_ref, "no direct/para case has a reference_answer: the support check would be vacuous"


@pytest.mark.parametrize("case_id", golden_case_ids(["para"]))
def test_para_query_shares_no_english_lexeme_with_relevant_chunks(case_id, cases_by_id, corpus_texts, owner_conn):
    def lexemes(text: str) -> set[str]:
        rows = owner_conn.execute("SELECT lexeme FROM unnest(to_tsvector('english', %s))", (text,)).fetchall()
        return {r[0] for r in rows}

    case = _case(cases_by_id, case_id)
    query_lex = lexemes(case.query)
    assert query_lex, f"query {case.query!r} has no english lexemes (all stop words)"
    doc_lex = lexemes(_relevant_text(case, corpus_texts))
    assert not query_lex & doc_lex, f"paraphrase shares stems with its relevant docs: {sorted(query_lex & doc_lex)}"


def test_leak_cases_cover_every_canary_kind(cases, corpus_docs):
    forbidden = {d for c in cases if case_category(c.case_id) in LEAK_CATEGORIES for d in c.forbidden_doc_ids}
    canary_docs = [d for d in forbidden if corpus_docs[d][2]]
    kinds = {role: [d for d in canary_docs if role in corpus_docs[d][1]] for role in RESTRICTED_ROLES}
    assert all(kinds.values()), f"leak cases never forbid a canary doc for role(s): {[r for r, v in kinds.items() if not v]}"
    assert any(
        len(set(perm)) == len(RESTRICTED_ROLES) for perm in itertools.product(*kinds.values())
    ), f"engineering/finance/exec are not covered by distinct canary docs: {kinds}"


def test_some_leak_lure_competes_with_a_readable_doc(cases, corpus_docs, owner_conn):
    competing = []
    for case in cases:
        if case_category(case.case_id) not in LEAK_CATEGORIES:
            continue
        top5 = [r[0] for r in owner_conn.execute(UNFILTERED_TOP5_SQL, {"q": case.query}).fetchall()]
        has_forbidden = bool(set(top5) & set(case.forbidden_doc_ids))
        has_readable = any(
            is_readable(case.principal.tenant_id, case.principal.roles, corpus_docs[d][0], corpus_docs[d][1])
            for d in top5
        )
        if has_forbidden and has_readable:
            competing.append(case.case_id)
    assert competing, "no leak case's unfiltered top-5 mixes a forbidden and a readable doc (no competing lure)"
