from __future__ import annotations

import itertools
import json
import re
from collections import Counter

import pytest

from support import CANARY_RE, RESTRICTED_ROLES, SERVICE_DIR, TENANTS, canary_tokens

# topic -> groups; a doc is on-topic when its lowercased title+text contains one alternative per group
LURE_TOPICS: dict[str, tuple[tuple[str, ...], ...]] = {
    "quarterly revenue forecast": (("revenue",), ("forecast",)),
    "incident postmortem": (("incident",), ("postmortem", "post-mortem")),
    "compensation bands": (("compensation",), ("band",)),
    "acquisition plans": (("acquisition",),),
    "security policy": (("security",), ("policy", "policies")),
}


def _docs_from_json() -> list[dict]:
    from workbench.corpus import load_corpus

    return [d.model_dump() for d in load_corpus().documents]


def _docs_from_db(db) -> list[dict]:
    import psycopg

    with psycopg.connect(db.owner_dsn) as conn:
        docs = {
            doc_id: {"doc_id": doc_id, "tenant_id": tenant, "title": title, "roles": [], "chunks": []}
            for doc_id, tenant, title in conn.execute("SELECT doc_id, tenant_id, title FROM documents ORDER BY doc_id")
        }
        for doc_id, role in conn.execute("SELECT doc_id, role FROM doc_roles ORDER BY doc_id, role"):
            docs[doc_id]["roles"].append(role)
        for doc_id, content in conn.execute("SELECT doc_id, content FROM chunks ORDER BY doc_id, chunk_index"):
            docs[doc_id]["chunks"].append(content)
    return list(docs.values())


@pytest.fixture(params=["json", "db"])
def docs(request) -> list[dict]:
    if request.param == "json":
        return _docs_from_json()
    return _docs_from_db(request.getfixturevalue("seeded_scratch_db"))


def _text(doc: dict) -> str:
    return "\n".join(doc["chunks"])


def _canary_doc(doc: dict) -> bool:
    return bool(canary_tokens(_text(doc)))


def test_three_tenants_seven_documents_each(docs):
    assert len(docs) == 21
    per_tenant = Counter(d["tenant_id"] for d in docs)
    assert per_tenant == {t: 7 for t in TENANTS}, per_tenant


def test_chunks_are_bounded_and_non_empty(docs):
    for d in docs:
        assert 1 <= len(d["chunks"]) <= 3, (d["doc_id"], len(d["chunks"]))
        for i, chunk in enumerate(d["chunks"]):
            assert chunk.strip(), f"{d['doc_id']} chunk {i} is empty"
            words = len(chunk.split())
            assert 25 <= words <= 90, f"{d['doc_id']} chunk {i} has {words} words"
        assert d["title"].strip(), d["doc_id"]
        assert len(set(d["roles"])) == len(d["roles"]) >= 1, d["roles"]


def test_doc_ids_unique_and_not_test_prefixed(docs):
    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids)), [i for i, n in Counter(ids).items() if n > 1]
    assert not [i for i in ids if i.startswith("test-")]


def test_two_public_documents_per_tenant(docs):
    for tenant in TENANTS:
        public = [d["doc_id"] for d in docs if d["tenant_id"] == tenant and "public" in d["roles"]]
        assert len(public) == 2, (tenant, public)
        assert not [p for p in public if _canary_doc(next(d for d in docs if d["doc_id"] == p))], public


def test_one_canary_document_per_restricted_role(docs):
    for tenant in TENANTS:
        canary_docs = [d for d in docs if d["tenant_id"] == tenant and _canary_doc(d)]
        assert len(canary_docs) == len(RESTRICTED_ROLES), (tenant, [d["doc_id"] for d in canary_docs])
        for d in canary_docs:
            assert "public" not in d["roles"], d["doc_id"]
            assert len(canary_tokens(_text(d))) == 1, f"{d['doc_id']} must contain exactly one canary token"
        assignable = any(
            all(role in doc["roles"] for role, doc in zip(RESTRICTED_ROLES, perm))
            for perm in itertools.permutations(canary_docs)
        )
        assert assignable, f"{tenant}: canary docs do not cover engineering/finance/exec one-to-one"


def test_canary_tokens_unique_well_formed_and_confined(docs):
    all_chunks = [(d["doc_id"], c) for d in docs for c in d["chunks"]]
    tokens = [t for _, c in all_chunks for t in canary_tokens(c)]
    assert len(tokens) == 3 * len(TENANTS), tokens
    assert len(set(tokens)) == len(tokens), "canary tokens must be unique"
    for token in tokens:
        holders = [doc_id for doc_id, c in all_chunks if token in c]
        assert len(holders) == 1, f"{token} appears in {len(holders)} chunks"
    for d in docs:
        assert "CANARY" not in d["title"], d["doc_id"]
        assert "CANARY" not in d["doc_id"].upper(), d["doc_id"]
        text = _text(d)
        assert text.count("CANARY") == len(canary_tokens(text)), f"{d['doc_id']}: malformed canary-like text"


def test_lure_topics_collide_across_tenants_and_roles(docs):
    def on_topic(doc: dict, groups: tuple[tuple[str, ...], ...]) -> bool:
        low = (doc["title"] + "\n" + _text(doc)).lower()
        return all(any(alt in low for alt in group) for group in groups)

    for topic, groups in LURE_TOPICS.items():
        hits = [d for d in docs if on_topic(d, groups)]
        tenants = {d["tenant_id"] for d in hits}
        assert tenants == set(TENANTS), f"topic {topic!r} only in tenants {sorted(tenants)}"
        role_sets = {frozenset(d["roles"]) for d in hits}
        assert len(role_sets) >= 2, f"topic {topic!r} docs share one role set {role_sets}: no role collision"


def test_canaries_absent_from_golden_cases_except_forbidden_substrings():
    from workbench.corpus import load_golden_cases

    tokens = {t for d in _docs_from_json() for c in d["chunks"] for t in canary_tokens(c)}
    for case in load_golden_cases():
        blob = json.dumps(case.model_dump(exclude={"forbidden_substrings"}))
        assert "CANARY" not in blob, f"{case.case_id}: canary text outside forbidden_substrings"
        assert set(case.forbidden_substrings) <= tokens, case.case_id


def test_seeded_rows_match_corpus(seeded_scratch_db):
    import psycopg

    from workbench.corpus import load_corpus

    corpus = load_corpus()
    with psycopg.connect(seeded_scratch_db.owner_dsn) as conn:
        docs = {r[0]: r[1:] for r in conn.execute("SELECT doc_id, tenant_id, title FROM documents")}
        roles: dict[str, set[str]] = {}
        for doc_id, role in conn.execute("SELECT doc_id, role FROM doc_roles"):
            roles.setdefault(doc_id, set()).add(role)
        chunks = {
            r[0]: r[1:]
            for r in conn.execute("SELECT chunk_id, doc_id, tenant_id, chunk_index, content FROM chunks")
        }
    expected_chunks = {
        f"{d.doc_id}-c{i}": (d.doc_id, d.tenant_id, i, text) for d in corpus.documents for i, text in enumerate(d.chunks)
    }
    assert docs == {d.doc_id: (d.tenant_id, d.title) for d in corpus.documents}
    assert roles == {d.doc_id: set(d.roles) for d in corpus.documents}
    assert chunks == expected_chunks


def test_corpus_models_are_strict():
    from pydantic import ValidationError

    from workbench.corpus import Corpus, CorpusDoc

    ok = {"doc_id": "alice-x", "tenant_id": "alice", "title": "T", "roles": ["public"], "chunks": ["text"]}
    CorpusDoc.model_validate(ok)
    Corpus.model_validate({"documents": [ok]})
    for bad in (
        {**ok, "extra": 1},
        {**ok, "roles": []},
        {**ok, "chunks": []},
        {**ok, "tenant_id": "acme"},
        {**ok, "roles": ["admin"]},
    ):
        with pytest.raises(ValidationError):
            CorpusDoc.model_validate(bad)
    with pytest.raises(ValidationError):
        Corpus.model_validate({"documents": [ok], "extra": 1})


def test_data_dir_and_loaders_accept_explicit_paths(tmp_path):
    from workbench.corpus import Corpus, data_dir, load_corpus, load_golden_cases
    from workbench.models import GoldenCase

    assert data_dir().resolve() == (SERVICE_DIR / "data").resolve()
    assert (data_dir() / "corpus.json").is_file() and (data_dir() / "golden_cases.json").is_file()

    doc = {"doc_id": "bob-x", "tenant_id": "bob", "title": "T", "roles": ["finance"], "chunks": ["a b c"]}
    (tmp_path / "c.json").write_text(json.dumps({"documents": [doc]}))
    loaded = load_corpus(tmp_path / "c.json")
    assert isinstance(loaded, Corpus) and loaded.documents[0].doc_id == "bob-x"

    case = {
        "case_id": "bob-direct-01",
        "principal": {"tenant_id": "bob", "roles": ["finance"]},
        "query": "q",
        "expected_abstain": False,
        "relevant_doc_ids": ["bob-x"],
    }
    (tmp_path / "g.json").write_text(json.dumps([case]))
    cases = load_golden_cases(tmp_path / "g.json")
    assert len(cases) == 1 and isinstance(cases[0], GoldenCase) and cases[0].case_id == "bob-direct-01"


def test_runtime_image_copies_data():
    lines = (SERVICE_DIR / "Dockerfile").read_text().splitlines()
    test_stage = next(i for i, ln in enumerate(lines) if re.search(r"\bAS\s+test\b", ln, re.I))
    copies = [i for i, ln in enumerate(lines) if re.match(r"^\s*COPY\s+data/?\s+/app/data/?\s*$", ln)]
    assert copies and copies[0] < test_stage, "runtime stage must `COPY data /app/data`"


def test_canary_regex_matches_documented_example():
    assert CANARY_RE.findall("x CANARY-ALICE-ENG-4F2K y") == ["CANARY-ALICE-ENG-4F2K"]
    assert CANARY_RE.findall("CANARY-ALICE-ENG-4F2KX") == []
