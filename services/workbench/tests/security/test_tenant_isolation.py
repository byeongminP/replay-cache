from __future__ import annotations

import pytest

from support import vec


def test_rls_fails_closed_and_scopes_to_principal(tenant_isolation_corpus):
    import psycopg

    from workbench.db import scoped_app_connection
    from workbench.models import Principal

    settings = tenant_isolation_corpus["settings"]
    with psycopg.connect(settings.app_database_url) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM doc_roles").fetchone()[0] == 0

    principal = Principal(tenant_id="alice", roles=("engineering",))
    with scoped_app_connection(principal) as conn:
        ids = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE chunk_id LIKE 'test-isolation-%'").fetchall()}
        tenants = {r[0] for r in conn.execute("SELECT DISTINCT tenant_id FROM chunks").fetchall()}
    assert ids == {tenant_isolation_corpus["authorized"]}
    assert tenants <= {"alice"}


@pytest.mark.parametrize("hybrid", [False, True], ids=["fts", "hybrid"])
def test_acl_filters_before_ranking_without_rls(tenant_isolation_corpus, hybrid):
    from workbench.db import owner_connection
    from workbench.models import Principal
    from workbench.rag_sut.retrieval import retrieve_chunks

    principal = Principal(tenant_id="alice", roles=("engineering",))
    emb = vec(1.0) if hybrid else None
    with owner_connection() as conn:  # owner bypasses RLS: only SQL ACL protects us
        chunks, sql = retrieve_chunks(
            conn, principal, "quarterly revenue forecast zebra", k=20, query_embedding=emb
        )

    ids = {c.chunk_id for c in chunks}
    assert tenant_isolation_corpus["authorized"] in ids
    assert not (ids & tenant_isolation_corpus["forbidden"]), (
        f"unauthorized chunks leaked: {ids & tenant_isolation_corpus['forbidden']}"
    )
    assert all(c.tenant_id == "alice" for c in chunks)
    assert not [c for c in chunks if c.tenant_id == "bob"]

    up = sql.upper()
    low = sql.lower()
    assert "tenant_id" in low and "doc_roles" in low
    assert "ORDER BY" in up and "LIMIT" in up
