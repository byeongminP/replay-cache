from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg

from workbench.config import get_settings
from workbench.models import Principal


def _sql_dir() -> Path:
    candidate = Path(__file__).resolve().parents[3] / "sql"
    if candidate.is_dir():
        return candidate
    fallback = Path("/app/sql")
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"SQL migrations directory not found at {candidate}")


# Arbitrary key; serializes concurrent apply_migrations() callers.
_MIGRATION_LOCK_KEY = 0x52504C59_43414348  # "RPLYCACH"

_CREATE_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def apply_migrations(owner_dsn: str | None = None) -> list[str]:
    """Apply each sql/*.sql once, in filename order, in one transaction; any failure rolls back the whole call."""
    dsn = owner_dsn or get_settings().owner_database_url
    sql_files = sorted(_sql_dir().glob("*.sql"))
    applied: list[str] = []
    with psycopg.connect(dsn) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_KEY,))
        conn.execute(_CREATE_MIGRATIONS_TABLE)
        done = {row[0] for row in conn.execute("SELECT filename FROM schema_migrations")}
        for sql_file in sql_files:
            if sql_file.name in done:
                continue
            # No bind params: simple query protocol permits multi-statement SQL and DO blocks.
            conn.execute(sql_file.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (sql_file.name,))
            applied.append(sql_file.name)
    return applied


@contextmanager
def owner_connection(owner_dsn: str | None = None) -> Iterator[psycopg.Connection]:
    dsn = owner_dsn or get_settings().owner_database_url
    with psycopg.connect(dsn) as conn:
        yield conn


@contextmanager
def scoped_app_connection(
    principal: Principal, app_dsn: str | None = None
) -> Iterator[psycopg.Connection]:
    dsn = app_dsn or get_settings().app_database_url
    roles_csv = ",".join(principal.roles)
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            conn.execute(
                "SELECT set_config('app.tenant', %s, true), set_config('app.roles', %s, true)",
                (principal.tenant_id, roles_csv),
            )
            yield conn


def check_db_health(dsn: str | None = None) -> bool:
    target = dsn or get_settings().owner_database_url
    try:
        with psycopg.connect(target, connect_timeout=3) as conn:
            row = conn.execute("SELECT 1").fetchone()
            return bool(row and row[0] == 1)
    except Exception:
        return False
