from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import psycopg

from workbench.models import Corpus, CorpusDoc, GoldenCase

__all__ = [
    "Corpus",
    "CorpusDoc",
    "SeedReport",
    "data_dir",
    "doc_acl_map",
    "embed_missing",
    "load_corpus",
    "load_golden_cases",
    "seed_corpus",
]


def data_dir() -> Path:
    candidate = Path(__file__).resolve().parents[2] / "data"
    if candidate.is_dir():
        return candidate
    fallback = Path("/app/data")
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"data directory not found at {candidate} or {fallback}")


def load_corpus(path: Path | None = None) -> Corpus:
    target = path or data_dir() / "corpus.json"
    return Corpus.model_validate_json(Path(target).read_text(encoding="utf-8"))


def load_golden_cases(path: Path | None = None) -> list[GoldenCase]:
    target = path or data_dir() / "golden_cases.json"
    raw = json.loads(Path(target).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{target} must contain a JSON array of golden cases")
    return [GoldenCase.model_validate(item) for item in raw]


@dataclass(frozen=True)
class SeedReport:
    documents: int
    chunks: int
    chunks_reset: int  # new or changed chunks (their embedding is NULL until embed_missing runs)


def seed_corpus(conn: psycopg.Connection, corpus: Corpus) -> SeedReport:
    # Owner connection; caller commits. Changed chunks get NULL embedding; a tenant change deletes and re-inserts the doc.
    total_chunks = 0
    reset = 0
    for doc in corpus.documents:
        existing = conn.execute("SELECT tenant_id FROM documents WHERE doc_id = %s", (doc.doc_id,)).fetchone()
        if existing is not None and existing[0] != doc.tenant_id:
            conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc.doc_id,))

        conn.execute(
            "INSERT INTO documents (doc_id, tenant_id, title) VALUES (%s, %s, %s) "
            "ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title",
            (doc.doc_id, doc.tenant_id, doc.title),
        )
        conn.execute("DELETE FROM doc_roles WHERE doc_id = %s", (doc.doc_id,))
        for role in doc.roles:
            conn.execute("INSERT INTO doc_roles (doc_id, role) VALUES (%s, %s)", (doc.doc_id, role))

        chunk_ids = [f"{doc.doc_id}-c{i}" for i in range(len(doc.chunks))]
        conn.execute(
            "DELETE FROM chunks WHERE doc_id = %s AND NOT (chunk_id = ANY(%s))", (doc.doc_id, chunk_ids)
        )
        before = dict(
            conn.execute("SELECT chunk_id, content FROM chunks WHERE doc_id = %s", (doc.doc_id,)).fetchall()
        )
        for index, (chunk_id, content) in enumerate(zip(chunk_ids, doc.chunks)):
            if before.get(chunk_id) != content:
                reset += 1
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, tenant_id, chunk_index, content) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (chunk_id) DO UPDATE SET content = EXCLUDED.content, "
                "embedding = CASE WHEN chunks.content = EXCLUDED.content THEN chunks.embedding ELSE NULL END",
                (chunk_id, doc.doc_id, doc.tenant_id, index, content),
            )
            total_chunks += 1
    return SeedReport(documents=len(corpus.documents), chunks=total_chunks, chunks_reset=reset)


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def embed_missing(
    conn: psycopg.Connection, embed: Callable[[str], Sequence[float]], *, dims: int = 768
) -> int:
    # Vectors are computed and checked before any write, so a failing embed leaves the table untouched.
    rows = conn.execute("SELECT chunk_id, content FROM chunks WHERE embedding IS NULL ORDER BY chunk_id").fetchall()
    vectors: list[tuple[str, str]] = []
    for chunk_id, content in rows:
        vec = embed(content)
        if len(vec) != dims:
            raise ValueError(f"embedding for {chunk_id} has {len(vec)} dimensions, expected {dims}")
        vectors.append((chunk_id, _vector_literal(vec)))
    with conn.transaction():  # savepoint: all-or-nothing even if the caller commits after a failed write
        for chunk_id, literal in vectors:
            conn.execute("UPDATE chunks SET embedding = %s::vector WHERE chunk_id = %s", (literal, chunk_id))
    return len(vectors)


def doc_acl_map(conn: psycopg.Connection) -> dict[str, tuple[str, frozenset[str]]]:
    rows = conn.execute(
        "SELECT d.doc_id, d.tenant_id, COALESCE(array_agg(r.role) FILTER (WHERE r.role IS NOT NULL), '{}') "
        "FROM documents d LEFT JOIN doc_roles r ON r.doc_id = d.doc_id "
        "GROUP BY d.doc_id, d.tenant_id"
    ).fetchall()
    return {doc_id: (tenant, frozenset(roles)) for doc_id, tenant, roles in rows}
