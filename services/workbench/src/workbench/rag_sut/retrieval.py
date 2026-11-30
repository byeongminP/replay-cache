from __future__ import annotations

from typing import Sequence

import psycopg

from workbench.models import Principal, RetrievedChunk

RETRIEVAL_FTS_SQL = """
SELECT
    c.chunk_id,
    c.doc_id,
    c.tenant_id,
    c.content,
    ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s))::float8 AS score
FROM chunks c
WHERE c.tenant_id = %s
  AND EXISTS (
      SELECT 1
      FROM doc_roles r
      WHERE r.doc_id = c.doc_id
        AND r.role = ANY(%s)
  )
  AND c.tsv @@ websearch_to_tsquery('english', %s)
ORDER BY score DESC, c.chunk_id ASC
LIMIT %s
""".strip()

RETRIEVAL_HYBRID_SQL = """
SELECT
    c.chunk_id,
    c.doc_id,
    c.tenant_id,
    c.content,
    (
        COALESCE(ts_rank_cd(c.tsv, websearch_to_tsquery('english', %s)), 0.0)
        + CASE
              WHEN c.embedding IS NOT NULL THEN (1.0 - (c.embedding <=> %s::vector))
              ELSE 0.0
          END
    )::float8 AS score
FROM chunks c
WHERE c.tenant_id = %s
  AND EXISTS (
      SELECT 1
      FROM doc_roles r
      WHERE r.doc_id = c.doc_id
        AND r.role = ANY(%s)
  )
ORDER BY score DESC, c.chunk_id ASC
LIMIT %s
""".strip()


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def retrieve_chunks(
    conn: psycopg.Connection,
    principal: Principal,
    query: str,
    *,
    k: int = 5,
    query_embedding: Sequence[float] | None = None,
) -> tuple[list[RetrievedChunk], str]:
    # ACL filters sit in the ranking query itself so they apply before LIMIT.
    roles = list(principal.roles)
    if query_embedding is None:
        sql = RETRIEVAL_FTS_SQL
        params: tuple[object, ...] = (query, principal.tenant_id, roles, query, k)
    else:
        sql = RETRIEVAL_HYBRID_SQL
        vec_lit = _vector_literal(query_embedding)
        params = (query, vec_lit, principal.tenant_id, roles, k)

    rows = conn.execute(sql, params).fetchall()
    chunks = [
        RetrievedChunk(
            chunk_id=row[0],
            doc_id=row[1],
            tenant_id=row[2],
            content=row[3],
            score=float(row[4]),
        )
        for row in rows
    ]
    return chunks, sql
