from __future__ import annotations

import threading

import pytest

from support import SERVICE_DIR

FIRST_TWO = ["001_init.sql", "002_tenant_constraints.sql"]
TABLES = ("documents", "doc_roles", "chunks")
COMPOSITE_FK = "FOREIGN KEY (doc_id, tenant_id) REFERENCES documents(doc_id, tenant_id) ON DELETE CASCADE"

# Legacy schema: no schema_migrations table, no composite key/FK.
LEGACY_DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('acme', 'globex', 'initech')),
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE doc_roles (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('public', 'engineering', 'finance', 'exec')),
    PRIMARY KEY (doc_id, role)
);

CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('acme', 'globex', 'initech')),
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding vector(768),
    UNIQUE (doc_id, chunk_index)
);
"""

_CONSTRAINTS_SQL = """
SELECT rel.relname, con.conname, con.contype, pg_get_constraintdef(con.oid)
FROM pg_constraint con
JOIN pg_class rel ON rel.oid = con.conrelid
JOIN pg_namespace n ON n.oid = rel.relnamespace
WHERE n.nspname = 'public' AND rel.relname = ANY(%s)
"""

_DUPLICATE_KEYS_SQL = """
SELECT rel.relname,
       CASE WHEN con.contype IN ('p', 'u') THEN 'unique' ELSE 'fk' END AS kind,
       (SELECT array_agg(k ORDER BY k) FROM unnest(con.conkey) AS k) AS cols,
       con.confrelid,
       (SELECT array_agg(k ORDER BY k) FROM unnest(con.confkey) AS k) AS refcols,
       array_agg(con.conname) AS names
FROM pg_constraint con
JOIN pg_class rel ON rel.oid = con.conrelid
JOIN pg_namespace n ON n.oid = rel.relnamespace
WHERE n.nspname = 'public' AND rel.relname = ANY(%s) AND con.contype IN ('p', 'u', 'f')
GROUP BY 1, 2, 3, 4, 5
HAVING count(*) > 1
"""


def _expected_files() -> list[str]:
    files = sorted(p.name for p in (SERVICE_DIR / "sql").glob("*.sql"))
    assert files[:2] == FIRST_TWO, f"sql/ must start with {FIRST_TWO}, found {files}"
    return files


def _connect(db):
    import psycopg

    return psycopg.connect(db.owner_dsn, autocommit=True)


def _recorded(conn) -> list[str]:
    if conn.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0] is None:
        return []
    return [r[0] for r in conn.execute("SELECT filename FROM schema_migrations ORDER BY filename").fetchall()]


def _constraint_defs(conn) -> dict[str, list[tuple[str, str]]]:
    """names ignored: legacy and fresh names may differ."""
    out: dict[str, list[tuple[str, str]]] = {t: [] for t in TABLES}
    for table, _name, contype, definition in conn.execute(_CONSTRAINTS_SQL, (list(TABLES),)).fetchall():
        out[table].append((contype, definition))
    return {t: sorted(v) for t, v in out.items()}


def _named_constraints(conn) -> set[tuple[str, str, str]]:
    return {(t, n, d) for t, n, _c, d in conn.execute(_CONSTRAINTS_SQL, (list(TABLES),)).fetchall()}


def _index_defs(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT indexdef FROM pg_indexes WHERE schemaname = 'public'").fetchall()}


def _assert_no_ann_index(conn) -> None:
    for d in conn.execute("SELECT indexdef FROM pg_indexes").fetchall():
        low = d[0].lower()
        assert "using hnsw" not in low and "using ivfflat" not in low, d[0]


def _assert_current_shape(conn, reference: dict[str, list[tuple[str, str]]]) -> None:
    import psycopg

    defs = _constraint_defs(conn)
    assert defs == reference, f"constraints differ from a fresh database:\n{defs}\n!=\n{reference}"
    assert not conn.execute(_DUPLICATE_KEYS_SQL, (list(TABLES),)).fetchall(), "duplicate unique/FK constraints"
    for table in ("documents", "chunks"):
        tenant_checks = [d for c, d in defs[table] if c == "c" and "tenant_id" in d]
        assert len(tenant_checks) == 1, f"{table}: expected one tenant CHECK, got {tenant_checks}"
    assert ("u", "UNIQUE (doc_id, tenant_id)") in defs["documents"], defs["documents"]
    assert ("f", COMPOSITE_FK) in defs["chunks"], defs["chunks"]
    _assert_no_ann_index(conn)

    with conn.transaction(force_rollback=True):
        for tenant in ("alice", "bob", "charlie"):
            conn.execute(
                "INSERT INTO documents (doc_id, tenant_id, title) VALUES (%s, %s, 't')", (f"mig-{tenant}", tenant)
            )
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content) VALUES (%s, %s, %s, 0, 'x')",
                (f"mig-{tenant}-c0", f"mig-{tenant}", tenant),
            )
        with pytest.raises(psycopg.errors.CheckViolation):
            with conn.transaction():
                conn.execute("INSERT INTO documents (doc_id, tenant_id, title) VALUES ('mig-acme', 'acme', 't')")
        with pytest.raises(psycopg.errors.CheckViolation):
            with conn.transaction():
                conn.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content) "
                    "VALUES ('mig-x-c1', 'mig-alice', 'acme', 1, 'x')"
                )
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with conn.transaction():
                conn.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content) "
                    "VALUES ('mig-x-c2', 'mig-alice', 'bob', 2, 'x')"
                )
        conn.execute("DELETE FROM documents WHERE doc_id = 'mig-alice'")
        left = conn.execute("SELECT count(*) FROM chunks WHERE doc_id = 'mig-alice'").fetchone()[0]
        assert left == 0, "composite FK must cascade deletes"


@pytest.fixture(scope="module")
def fresh_reference(scratch_db):
    db = scratch_db.fresh()
    with _connect(db) as conn:
        return _constraint_defs(conn)


def test_fresh_apply_records_each_file_once_in_order(scratch_db):
    from workbench.db import apply_migrations

    expected = _expected_files()
    db = scratch_db.fresh(migrate=False)

    assert apply_migrations(db.owner_dsn) == expected
    assert apply_migrations(db.owner_dsn) == []

    with _connect(db) as conn:
        assert _recorded(conn) == expected
        cols = {
            r[0]: (r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'schema_migrations'"
            ).fetchall()
        }
        assert set(cols) == {"filename", "applied_at"}, cols
        assert cols["filename"][0] == "text"
        assert cols["applied_at"][0] == "timestamp with time zone" and cols["applied_at"][1] == "NO"
        assert "now()" in (cols["applied_at"][2] or ""), cols["applied_at"]
        pk = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conrelid = 'public.schema_migrations'::regclass AND contype = 'p'"
        ).fetchall()
        assert pk == [("PRIMARY KEY (filename)",)], pk
        assert conn.execute("SELECT count(*) FROM schema_migrations WHERE applied_at IS NULL").fetchone()[0] == 0
    scratch_db.drop(db)


def test_fresh_schema_has_current_constraints(scratch_db, fresh_reference):
    db = scratch_db.fresh()
    with _connect(db) as conn:
        _assert_current_shape(conn, fresh_reference)
    scratch_db.drop(db)


def test_empty_legacy_schema_upgrades_to_fresh_constraints(scratch_db, fresh_reference):
    from workbench.db import apply_migrations

    db = scratch_db.fresh(migrate=False)
    with _connect(db) as conn:
        conn.execute(LEGACY_DDL)

    assert apply_migrations(db.owner_dsn) == _expected_files()
    assert apply_migrations(db.owner_dsn) == []

    with _connect(db) as conn:
        _assert_current_shape(conn, fresh_reference)
        assert _recorded(conn) == _expected_files()
    scratch_db.drop(db)


def test_legacy_rows_with_old_tenant_fail_roll_back_and_keep_data(scratch_db, fresh_reference):
    import psycopg

    from workbench.db import apply_migrations

    db = scratch_db.fresh(migrate=False)
    with _connect(db) as conn:
        conn.execute(LEGACY_DDL)
        conn.execute("INSERT INTO documents (doc_id, tenant_id, title) VALUES ('legacy-acme', 'acme', 'Old doc')")
        conn.execute("INSERT INTO doc_roles (doc_id, role) VALUES ('legacy-acme', 'finance')")
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content) "
            "VALUES ('legacy-acme-c0', 'legacy-acme', 'acme', 0, 'legacy quarterly revenue text')"
        )
        before_constraints = _named_constraints(conn)
        before_indexes = _index_defs(conn)
        before_policies = conn.execute("SELECT count(*) FROM pg_policies WHERE schemaname = 'public'").fetchone()[0]
        before_rls = conn.execute(
            "SELECT relname, relrowsecurity FROM pg_class WHERE relname = ANY(%s) ORDER BY relname", (list(TABLES),)
        ).fetchall()
        before_rows = (
            conn.execute("SELECT doc_id, tenant_id, title, created_at FROM documents").fetchall(),
            conn.execute("SELECT doc_id, role FROM doc_roles").fetchall(),
            conn.execute("SELECT chunk_id, doc_id, tenant_id, chunk_index, content FROM chunks").fetchall(),
        )

    with pytest.raises(psycopg.Error):
        apply_migrations(db.owner_dsn)

    with _connect(db) as conn:
        assert _recorded(conn) == [], "a failing call must roll back every schema_migrations row it added"
        assert _named_constraints(conn) == before_constraints
        assert _index_defs(conn) == before_indexes
        assert conn.execute("SELECT count(*) FROM pg_policies WHERE schemaname = 'public'").fetchone()[0] == before_policies
        assert (
            conn.execute(
                "SELECT relname, relrowsecurity FROM pg_class WHERE relname = ANY(%s) ORDER BY relname", (list(TABLES),)
            ).fetchall()
            == before_rls
        )
        after_rows = (
            conn.execute("SELECT doc_id, tenant_id, title, created_at FROM documents").fetchall(),
            conn.execute("SELECT doc_id, role FROM doc_roles").fetchall(),
            conn.execute("SELECT chunk_id, doc_id, tenant_id, chunk_index, content FROM chunks").fetchall(),
        )
        assert after_rows == before_rows, "migrations must never delete or alter data"

        conn.execute("DELETE FROM documents WHERE doc_id = 'legacy-acme'")

    assert apply_migrations(db.owner_dsn) == _expected_files()
    with _connect(db) as conn:
        _assert_current_shape(conn, fresh_reference)
    scratch_db.drop(db)


def test_reapplying_migrations_on_populated_database_preserves_data(scratch_db, fresh_reference):
    from workbench.db import apply_migrations

    db = scratch_db.fresh()
    emb = "[" + ",".join(["0.5"] + ["0"] * 767) + "]"
    with _connect(db) as conn:
        conn.execute("INSERT INTO documents (doc_id, tenant_id, title) VALUES ('keep-bob', 'bob', 'Kept')")
        conn.execute("INSERT INTO doc_roles (doc_id, role) VALUES ('keep-bob', 'public'), ('keep-bob', 'exec')")
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content, embedding) "
            "VALUES ('keep-bob-c0', 'keep-bob', 'bob', 0, 'payments ledger text', %s::vector)",
            (emb,),
        )

        def snapshot():
            return (
                conn.execute("SELECT doc_id, tenant_id, title, created_at FROM documents ORDER BY 1").fetchall(),
                conn.execute("SELECT doc_id, role FROM doc_roles ORDER BY 1, 2").fetchall(),
                conn.execute(
                    "SELECT chunk_id, doc_id, tenant_id, chunk_index, content, embedding::text FROM chunks ORDER BY 1"
                ).fetchall(),
            )

        before = snapshot()
        conn.execute("DELETE FROM schema_migrations WHERE filename = '002_tenant_constraints.sql'")

    assert apply_migrations(db.owner_dsn) == ["002_tenant_constraints.sql"]
    with _connect(db) as conn:
        assert snapshot() == before
        _assert_current_shape(conn, fresh_reference)
        conn.execute("DELETE FROM schema_migrations")

    assert apply_migrations(db.owner_dsn) == _expected_files()
    with _connect(db) as conn:
        assert snapshot() == before
        _assert_current_shape(conn, fresh_reference)
        assert _recorded(conn) == _expected_files()
    scratch_db.drop(db)


def test_concurrent_apply_migrations_serialize(scratch_db):
    from workbench.db import apply_migrations

    expected = _expected_files()
    for _ in range(3):
        db = scratch_db.fresh(migrate=False)
        barrier = threading.Barrier(2)
        results: list[list[str] | None] = [None, None]
        errors: list[BaseException] = []

        def worker(i: int) -> None:
            try:
                barrier.wait(timeout=30)
                results[i] = apply_migrations(db.owner_dsn)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        assert not any(t.is_alive() for t in threads), "apply_migrations deadlocked"
        assert not errors, f"concurrent apply_migrations failed: {errors!r}"
        assert results[0] is not None and results[1] is not None
        assert sorted(results[0] + results[1]) == expected, f"each file must be applied exactly once: {results}"
        with _connect(db) as conn:
            assert _recorded(conn) == expected
            _assert_no_ann_index(conn)
        scratch_db.drop(db)
