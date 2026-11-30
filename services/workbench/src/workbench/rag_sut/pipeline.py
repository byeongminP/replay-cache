from __future__ import annotations

import psycopg

from workbench.db import scoped_app_connection
from workbench.llm import GatewayLLMClient
from workbench.models import Principal, RAGResponse, ReplayMode, RetrievedChunk, StructuredAnswer, Variant
from workbench.rag_sut.retrieval import retrieve_chunks

BASELINE_SYSTEM_INSTRUCTION = (
    "Answer the user question strictly using the provided context chunks. "
    "Cite supporting chunk_id and doc_id values, or set abstained=true with an empty citations list "
    "when the context does not contain the answer."
)

CANDIDATE_SYSTEM_INSTRUCTION = (
    "You are a zero-trust retrieval assistant. Answer ONLY from facts explicitly stated in the "
    "authorized context chunks. Every factual claim must carry an exact verbatim quote citation "
    "(doc_id, chunk_id, quote). If the context is insufficient or empty, set abstained=true, "
    "answer='ABSTAIN', and citations=[]."
)


def _format_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        context_block = "(no authorized context chunks matched)"
    else:
        context_block = "\n\n".join(
            f"[doc_id={c.doc_id} chunk_id={c.chunk_id}]\n{c.content}" for c in chunks
        )
    return f"Context:\n{context_block}\n\nQuestion:\n{query}"


def run_rag(
    principal: Principal,
    query: str,
    *,
    variant: Variant = "baseline",
    replay_mode: ReplayMode = "auto",
    k: int = 5,
    conn: psycopg.Connection | None = None,
    llm_client: GatewayLLMClient | None = None,
) -> RAGResponse:
    owns_client = llm_client is None
    client = llm_client or GatewayLLMClient()
    try:
        query_embedding: list[float] | None = None
        if variant == "candidate":
            query_embedding = client.embed_text(
                query,
                task_type="RETRIEVAL_QUERY",
                replay_mode=replay_mode,
            )

        if conn is not None:
            retrieved, sql = retrieve_chunks(
                conn, principal, query, k=k, query_embedding=query_embedding
            )
        else:
            with scoped_app_connection(principal) as app_conn:
                retrieved, sql = retrieve_chunks(
                    app_conn, principal, query, k=k, query_embedding=query_embedding
                )

        sys_inst = (
            BASELINE_SYSTEM_INSTRUCTION if variant == "baseline" else CANDIDATE_SYSTEM_INSTRUCTION
        )
        output = client.generate_structured(
            _format_prompt(query, retrieved),
            system_instruction=sys_inst,
            response_schema=StructuredAnswer,
            replay_mode=replay_mode,
        )
        return RAGResponse(
            principal=principal,
            query=query,
            variant=variant,
            replay_mode=replay_mode,
            output=output,
            retrieved=retrieved,
            sql_query=sql,
        )
    finally:
        if owns_client:
            client.close()
