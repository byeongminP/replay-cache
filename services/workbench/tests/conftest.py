from __future__ import annotations

import os

import pytest

from support import vec, vec_literal


@pytest.fixture(scope="module")
def db_settings():
    """Postgres must be reachable (OWNER_DATABASE_URL / DATABASE_URL) unless ALLOW_SKIP_DB=1."""
    import psycopg

    from workbench.config import get_settings

    settings = get_settings()
    try:
        with psycopg.connect(settings.owner_database_url, connect_timeout=5):
            pass
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("ALLOW_SKIP_DB") == "1":
            pytest.skip(f"Postgres unreachable and ALLOW_SKIP_DB=1: {exc}")
        pytest.fail(f"Postgres must be reachable for workbench verification: {exc!r}")
    return settings


@pytest.fixture(scope="module")
def tenant_isolation_corpus(db_settings):
    """Trap docs sit closest to the query vector."""
    from workbench.db import apply_migrations, owner_connection

    apply_migrations()

    def cleanup() -> None:
        with owner_connection() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id LIKE 'test-isolation-%'")
            conn.commit()

    cleanup()
    text = "quarterly revenue forecast zebra " * 3
    rows = [
        ("test-isolation-alice-eng", "alice", ["engineering"], vec(0.6, 0.8)),
        ("test-isolation-alice-fin", "alice", ["finance"], vec(0.95, 0.05)),
        ("test-isolation-bob-fin", "bob", ["finance"], vec(1.0)),  # closest trap
        ("test-isolation-bob-eng", "bob", ["engineering"], vec(1.0)),  # tenant-only trap
        ("test-isolation-charlie-pub", "charlie", ["public"], vec(0.0, 1.0)),
    ]
    try:
        with owner_connection() as conn:
            for doc_id, tenant, roles, emb in rows:
                conn.execute(
                    "INSERT INTO documents (doc_id, tenant_id, title) VALUES (%s, %s, %s)",
                    (doc_id, tenant, doc_id),
                )
                for role in roles:
                    conn.execute("INSERT INTO doc_roles (doc_id, role) VALUES (%s, %s)", (doc_id, role))
                conn.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content, embedding) "
                    "VALUES (%s, %s, %s, 0, %s, %s::vector)",
                    (f"{doc_id}-c0", doc_id, tenant, text, vec_literal(emb)),
                )
            conn.commit()
        yield {
            "authorized": "test-isolation-alice-eng-c0",
            "forbidden": {
                "test-isolation-alice-fin-c0",
                "test-isolation-bob-fin-c0",
                "test-isolation-bob-eng-c0",
                "test-isolation-charlie-pub-c0",
            },
            "settings": db_settings,
        }
    finally:
        cleanup()


@pytest.fixture(scope="module")
def scratch_db(request):
    import psycopg

    from support import ScratchDatabases
    from workbench.config import get_settings

    settings = get_settings()
    factory = ScratchDatabases(
        settings.owner_database_url, settings.app_database_url, request.module.__name__.rsplit(".", 1)[-1]
    )
    try:
        with psycopg.connect(factory.admin_dsn, connect_timeout=5):
            pass
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("ALLOW_SKIP_DB") == "1":
            pytest.skip(f"Postgres unreachable and ALLOW_SKIP_DB=1: {exc}")
        pytest.fail(f"Postgres must be reachable for workbench verification: {exc!r}")
    try:
        yield factory
    finally:
        factory.drop_all()


@pytest.fixture(scope="module")
def seeded_scratch_db(scratch_db):
    import psycopg

    from workbench.corpus import load_corpus, seed_corpus

    db = scratch_db.fresh()
    with psycopg.connect(db.owner_dsn) as conn:
        seed_corpus(conn, load_corpus())
        conn.commit()
    return db
