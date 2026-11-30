from __future__ import annotations


def test_migrations_idempotent_and_no_ann_index(tenant_isolation_corpus):
    from workbench.db import apply_migrations, owner_connection

    apply_migrations()
    apply_migrations()
    with owner_connection() as conn:
        defs = [
            r[0]
            for r in conn.execute(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'chunks'"
            ).fetchall()
        ]
        all_defs = [r[0] for r in conn.execute("SELECT indexdef FROM pg_indexes").fetchall()]
    assert defs, "chunks has no indexes at all (expected at least its primary key)"
    for d in defs + all_defs:
        low = d.lower()
        assert "using hnsw" not in low and "using ivfflat" not in low, d
