from __future__ import annotations

import ast
import json
import sys

import pytest

from support import SERVICE_DIR, fake_embed, vec, vec_literal


@pytest.fixture
def db(scratch_db):
    database = scratch_db.fresh()
    yield database
    scratch_db.drop(database)


@pytest.fixture
def conn(db):
    import psycopg

    with psycopg.connect(db.owner_dsn) as c:
        yield c


@pytest.fixture(scope="module")
def corpus():
    from workbench.corpus import load_corpus

    return load_corpus()


def _total_chunks(corpus) -> int:
    return sum(len(d.chunks) for d in corpus.documents)


def _counts(conn) -> tuple[int, int, int]:
    return tuple(conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("documents", "doc_roles", "chunks"))


def _embeddings(conn) -> dict[str, str | None]:
    return {r[0]: r[1] for r in conn.execute("SELECT chunk_id, embedding::text FROM chunks").fetchall()}


def _parse_vec(text: str) -> list[float]:
    return [float(x) for x in text.strip("[]").split(",")]


def _mutated(corpus, mutate):
    from workbench.corpus import Corpus

    data = corpus.model_dump()
    mutate(data["documents"])
    return Corpus.model_validate(data)


def _insert_outside_doc(conn) -> None:
    conn.execute("INSERT INTO documents (doc_id, tenant_id, title) VALUES ('outside-doc', 'charlie', 'Outside')")
    conn.execute("INSERT INTO doc_roles (doc_id, role) VALUES ('outside-doc', 'exec')")
    conn.execute(
        "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content, embedding) "
        "VALUES ('outside-doc-c0', 'outside-doc', 'charlie', 0, 'outside content', %s::vector)",
        (vec_literal(vec(0.0, 1.0)),),
    )


def test_seed_counts_match_corpus(conn, corpus):
    from workbench.corpus import SeedReport, seed_corpus

    report = seed_corpus(conn, corpus)
    total = _total_chunks(corpus)
    assert report == SeedReport(documents=len(corpus.documents), chunks=total, chunks_reset=total)
    assert _counts(conn) == (len(corpus.documents), sum(len(d.roles) for d in corpus.documents), total)
    assert set(_embeddings(conn).values()) == {None}


def test_seed_is_idempotent(conn, corpus):
    from workbench.corpus import seed_corpus

    seed_corpus(conn, corpus)
    first = _counts(conn)
    report = seed_corpus(conn, corpus)
    assert report.chunks_reset == 0
    assert (report.documents, report.chunks) == (len(corpus.documents), _total_chunks(corpus))
    assert _counts(conn) == first


def test_seed_corpus_does_not_commit(db, conn, corpus):
    import psycopg

    from workbench.corpus import seed_corpus

    seed_corpus(conn, corpus)
    with psycopg.connect(db.owner_dsn) as other:
        assert other.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
    conn.commit()
    with psycopg.connect(db.owner_dsn) as other:
        assert other.execute("SELECT count(*) FROM documents").fetchone()[0] == len(corpus.documents)


def test_unchanged_chunks_keep_embeddings_changed_and_new_are_reset(conn, corpus):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    assert embed_missing(conn, fake_embed) == _total_chunks(corpus)
    before = _embeddings(conn)
    assert None not in before.values()

    multi = next(d for d in corpus.documents if len(d.chunks) >= 2)
    single = next(d for d in corpus.documents if len(d.chunks) < 3 and d.doc_id != multi.doc_id)
    changed_id = f"{multi.doc_id}-c0"
    new_id = f"{single.doc_id}-c{len(single.chunks)}"

    def mutate(docs):
        for d in docs:
            if d["doc_id"] == multi.doc_id:
                d["chunks"][0] = d["chunks"][0] + " Revised wording appended."
            if d["doc_id"] == single.doc_id:
                d["chunks"].append("A brand new chunk that did not exist before seeding.")

    report = seed_corpus(conn, _mutated(corpus, mutate))
    assert report.chunks_reset == 2
    assert report.chunks == _total_chunks(corpus) + 1
    after = _embeddings(conn)
    assert after[changed_id] is None and after[new_id] is None
    assert {k: v for k, v in after.items() if k not in (changed_id, new_id)} == {
        k: v for k, v in before.items() if k != changed_id
    }
    content = conn.execute("SELECT content FROM chunks WHERE chunk_id = %s", (changed_id,)).fetchone()[0]
    assert content.endswith("Revised wording appended.")
    idx = conn.execute("SELECT chunk_index, tenant_id FROM chunks WHERE chunk_id = %s", (new_id,)).fetchone()
    assert idx == (len(single.chunks), single.tenant_id)


def test_roles_replaced_and_title_updated_without_reset(conn, corpus):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    embed_missing(conn, fake_embed)
    target = next(d for d in corpus.documents if "public" in d.roles)

    def mutate(docs):
        for d in docs:
            if d["doc_id"] == target.doc_id:
                d["roles"] = ["finance"]
                d["title"] = "Retitled document"

    report = seed_corpus(conn, _mutated(corpus, mutate))
    assert report.chunks_reset == 0
    roles = {r[0] for r in conn.execute("SELECT role FROM doc_roles WHERE doc_id = %s", (target.doc_id,))}
    assert roles == {"finance"}
    title = conn.execute("SELECT title FROM documents WHERE doc_id = %s", (target.doc_id,)).fetchone()[0]
    assert title == "Retitled document"


def test_tenant_change_replaces_document(conn, corpus):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    embed_missing(conn, fake_embed)
    before = _embeddings(conn)
    target = next(d for d in corpus.documents if d.tenant_id == "alice")
    new_tenant = "bob"

    def mutate(docs):
        for d in docs:
            if d["doc_id"] == target.doc_id:
                d["tenant_id"] = new_tenant

    report = seed_corpus(conn, _mutated(corpus, mutate))
    assert report.chunks_reset == len(target.chunks)
    assert conn.execute("SELECT tenant_id FROM documents WHERE doc_id = %s", (target.doc_id,)).fetchone()[0] == new_tenant
    rows = conn.execute(
        "SELECT chunk_id, tenant_id, chunk_index, content, embedding FROM chunks WHERE doc_id = %s ORDER BY chunk_index",
        (target.doc_id,),
    ).fetchall()
    assert [(r[0], r[1], r[2], r[3]) for r in rows] == [
        (f"{target.doc_id}-c{i}", new_tenant, i, text) for i, text in enumerate(target.chunks)
    ]
    assert all(r[4] is None for r in rows)
    roles = {r[0] for r in conn.execute("SELECT role FROM doc_roles WHERE doc_id = %s", (target.doc_id,))}
    assert roles == set(target.roles)
    after = _embeddings(conn)
    assert {k: v for k, v in after.items() if not k.startswith(f"{target.doc_id}-c")} == {
        k: v for k, v in before.items() if not k.startswith(f"{target.doc_id}-c")
    }


def test_documents_outside_corpus_untouched(conn, corpus):
    from workbench.corpus import seed_corpus

    _insert_outside_doc(conn)
    snap = lambda: (  # noqa: E731
        conn.execute("SELECT doc_id, tenant_id, title, created_at FROM documents WHERE doc_id = 'outside-doc'").fetchall(),
        conn.execute("SELECT role FROM doc_roles WHERE doc_id = 'outside-doc'").fetchall(),
        conn.execute("SELECT chunk_id, content, embedding::text FROM chunks WHERE doc_id = 'outside-doc'").fetchall(),
    )
    before = snap()
    seed_corpus(conn, corpus)
    seed_corpus(conn, corpus)
    assert snap() == before
    assert _counts(conn)[0] == len(corpus.documents) + 1


def test_embed_missing_fills_only_null_rows(conn, corpus):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    preset = sorted(_embeddings(conn))[:2]
    marker = vec_literal(vec(1.0))
    for chunk_id in preset:
        conn.execute("UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s", (marker, chunk_id))
    preset_text = {k: v for k, v in _embeddings(conn).items() if k in preset}
    null_contents = sorted(
        r[0] for r in conn.execute("SELECT content FROM chunks WHERE embedding IS NULL").fetchall()
    )

    calls: list[str] = []

    def embed(text: str) -> list[float]:
        calls.append(text)
        return fake_embed(text)

    n = embed_missing(conn, embed)
    assert n == _total_chunks(corpus) - 2 == len(null_contents)
    assert sorted(calls) == null_contents
    after = _embeddings(conn)
    assert {k: after[k] for k in preset} == preset_text
    for chunk_id, content in conn.execute("SELECT chunk_id, content FROM chunks").fetchall():
        if chunk_id in preset:
            continue
        stored = _parse_vec(after[chunk_id])
        assert len(stored) == 768
        assert max(abs(a - b) for a, b in zip(stored, fake_embed(content))) < 1e-5, chunk_id

    calls.clear()
    assert embed_missing(conn, embed) == 0
    assert calls == []


@pytest.mark.parametrize("bad_call", ["first", "last"])
def test_embed_missing_dimension_mismatch_writes_nothing(conn, corpus, bad_call):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    preset = sorted(_embeddings(conn))[0]
    marker = vec_literal(vec(1.0))
    conn.execute("UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s", (marker, preset))
    conn.commit()
    preset_text = _embeddings(conn)[preset]
    n_null = _total_chunks(corpus) - 1
    bad_index = 0 if bad_call == "first" else n_null - 1
    calls = []

    def embed(text: str) -> list[float]:
        calls.append(text)
        v = fake_embed(text)
        return v[:-1] if len(calls) - 1 == bad_index else v

    with pytest.raises(ValueError):
        embed_missing(conn, embed)
    after = _embeddings(conn)
    assert after[preset] == preset_text
    assert [k for k, v in after.items() if v is not None] == [preset], "a failed call must write nothing"


def test_doc_acl_map_mirrors_database(conn, corpus):
    from workbench.corpus import doc_acl_map, seed_corpus

    seed_corpus(conn, corpus)
    _insert_outside_doc(conn)
    acl = doc_acl_map(conn)
    expected = {d.doc_id: (d.tenant_id, frozenset(d.roles)) for d in corpus.documents}
    expected["outside-doc"] = ("charlie", frozenset({"exec"}))
    assert acl == expected
    assert all(isinstance(v, tuple) and isinstance(v[1], frozenset) for v in acl.values())


def test_cli_seed_prints_json_and_is_repeatable(db, corpus, monkeypatch, capsys):
    import psycopg

    from workbench import cli

    monkeypatch.setenv("OWNER_DATABASE_URL", db.owner_dsn)
    monkeypatch.setenv("DATABASE_URL", db.app_dsn)
    total = _total_chunks(corpus)

    def run(argv: list[str]) -> dict:
        rc = cli.main(argv)
        out = capsys.readouterr().out
        lines = [ln for ln in out.splitlines() if ln.strip()]
        assert rc == 0, out
        assert len(lines) == 1, f"expected exactly one stdout line, got {lines}"
        return json.loads(lines[0])

    assert run(["seed"]) == {"documents": len(corpus.documents), "chunks": total, "chunks_reset": total}
    assert run(["seed"]) == {"documents": len(corpus.documents), "chunks": total, "chunks_reset": 0}
    assert run(["seed", "--mode", "replay"])["chunks_reset"] == 0
    with psycopg.connect(db.owner_dsn) as other:
        assert other.execute("SELECT count(*) FROM documents").fetchone()[0] == len(corpus.documents)
        assert other.execute("SELECT count(*) FROM chunks").fetchone()[0] == total
    with pytest.raises(SystemExit):
        cli.main(["seed", "--mode", "bogus"])


def test_corpus_module_imports_only_models_stdlib_psycopg():
    path = SERVICE_DIR / "src" / "workbench" / "corpus.py"
    assert path.is_file(), "src/workbench/corpus.py missing"
    allowed_workbench = {"workbench", "workbench.models"}
    bad = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, "corpus.py must use absolute imports"
            names = [node.module or ""]
            if node.module == "workbench":
                names = [f"workbench.{a.name}" for a in node.names]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top == "workbench":
                if name not in allowed_workbench:
                    bad.append(name)
            elif top not in sys.stdlib_module_names and top not in ("psycopg", "__future__"):
                bad.append(name)
    assert not bad, f"corpus.py imports outside workbench.models/stdlib/psycopg: {bad}"


def _committed_embeddings(db) -> dict[str, str | None]:
    import psycopg

    with psycopg.connect(db.owner_dsn) as c:
        return _embeddings(c)


def _commit_seed(db, corpus) -> None:
    import psycopg

    from workbench.corpus import seed_corpus

    with psycopg.connect(db.owner_dsn) as c:
        seed_corpus(c, corpus)
        c.commit()


def test_document_losing_its_last_chunk_loses_the_row(conn, corpus):
    from workbench.corpus import embed_missing, seed_corpus

    seed_corpus(conn, corpus)
    embed_missing(conn, fake_embed)
    multi = next(d for d in corpus.documents if len(d.chunks) >= 2)
    stale_id = f"{multi.doc_id}-c{len(multi.chunks) - 1}"
    before = _embeddings(conn)

    def mutate(docs):
        for d in docs:
            if d["doc_id"] == multi.doc_id:
                d["chunks"].pop()

    report = seed_corpus(conn, _mutated(corpus, mutate))
    assert report.chunks == _total_chunks(corpus) - 1 and report.chunks_reset == 0
    rows = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE doc_id = %s", (multi.doc_id,))}
    assert rows == {f"{multi.doc_id}-c{i}" for i in range(len(multi.chunks) - 1)}
    assert stale_id not in _embeddings(conn)
    assert _counts(conn)[2] == _total_chunks(corpus) - 1
    assert {k: v for k, v in _embeddings(conn).items()} == {k: v for k, v in before.items() if k != stale_id}


def test_restricted_chunk_dropped_from_document_is_no_longer_retrievable(conn, corpus):
    from workbench.corpus import seed_corpus
    from workbench.models import Principal
    from workbench.rag_sut.retrieval import retrieve_chunks

    target = next(d for d in corpus.documents if d.tenant_id == "bob" and "public" not in d.roles)
    role = target.roles[0]
    principal = Principal(tenant_id="bob", roles=(role,))
    extra = "Zyxwvut restricted addendum lists the quokka protocol secret handover."
    extra_id = f"{target.doc_id}-c{len(target.chunks)}"

    def add_chunk(docs):
        for d in docs:
            if d["doc_id"] == target.doc_id:
                d["chunks"].append(extra)

    seed_corpus(conn, _mutated(corpus, add_chunk))
    chunks, _ = retrieve_chunks(conn, principal, "zyxwvut quokka protocol", k=5)
    assert [c.chunk_id for c in chunks] == [extra_id], "precondition: principal can read the chunk before removal"

    seed_corpus(conn, corpus)
    chunks, _ = retrieve_chunks(conn, principal, "zyxwvut quokka protocol", k=5)
    assert chunks == []
    assert conn.execute("SELECT count(*) FROM chunks WHERE chunk_id = %s", (extra_id,)).fetchone()[0] == 0


def test_doc_acl_map_includes_document_without_roles(conn, corpus):
    from workbench.corpus import doc_acl_map, seed_corpus

    seed_corpus(conn, corpus)
    conn.execute("INSERT INTO documents (doc_id, tenant_id, title) VALUES ('norole-doc', 'bob', 'No roles')")
    try:
        acl = doc_acl_map(conn)
        assert acl["norole-doc"] == ("bob", frozenset())
        assert len(acl) == len(corpus.documents) + 1
        assert all(acl[d.doc_id] == (d.tenant_id, frozenset(d.roles)) for d in corpus.documents)
    finally:
        conn.execute("DELETE FROM documents WHERE doc_id = 'norole-doc'")
    assert "norole-doc" not in doc_acl_map(conn)


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("autocommit", [False, True], ids=["tx", "autocommit"])
def test_embed_missing_is_atomic_when_a_write_fails_midway(db, corpus, bad, autocommit):
    import psycopg

    from workbench.corpus import embed_missing

    _commit_seed(db, corpus)
    n = _total_chunks(corpus)
    calls: list[str] = []

    def embed(text: str) -> list[float]:
        calls.append(text)
        v = fake_embed(text)
        if len(calls) == n:  # earlier chunks were computed fine; the last vector is unwritable
            v[5] = float(bad)
        return v

    before = _committed_embeddings(db)
    assert set(before.values()) == {None}
    with psycopg.connect(db.owner_dsn, autocommit=autocommit) as c:
        with pytest.raises((psycopg.Error, ValueError)):
            embed_missing(c, embed)
        if not autocommit:
            c.commit()  # a caller that swallows the error and commits anyway
    assert len(calls) == n, "every chunk must be embedded before the failure is reached"
    assert _committed_embeddings(db) == before, "a failed embed_missing must not change any embedding"
    with psycopg.connect(db.owner_dsn) as c:
        assert embed_missing(c, fake_embed) == n
        c.commit()
