"""Changing any prompt character changes the replay cache key and invalidates recordings."""

from __future__ import annotations

import json
from typing import Sequence

from workbench.llm import GatewayLLMClient
from workbench.models import JudgeVerdict, ReplayMode, RetrievedChunk, StructuredAnswer

JUDGE_SYSTEM_INSTRUCTION = (
    "You are a strict faithfulness grader for retrieval-augmented answers. "
    "Given a question, the context chunks that were available, and an answer with citations, "
    "decide whether every claim in the answer is supported by the context. "
    "Set faithful=true only if each claim is backed by the context and each citation quote appears in the cited chunk. "
    "An answer that abstains and makes no claims is faithful. "
    "Give a one-sentence rationale."
)


def format_judge_prompt(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    output: StructuredAnswer,
) -> str:
    if retrieved:
        context = "\n\n".join(
            f"[doc_id={c.doc_id} chunk_id={c.chunk_id}]\n{c.content}" for c in retrieved
        )
    else:
        context = "(no context chunks)"
    answer_block = json.dumps(output.model_dump(), sort_keys=True, ensure_ascii=False, indent=2)
    return f"Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer:\n{answer_block}"


def judge_response(
    client: GatewayLLMClient,
    query: str,
    retrieved: Sequence[RetrievedChunk],
    output: StructuredAnswer,
    *,
    replay_mode: ReplayMode = "replay",
) -> JudgeVerdict:
    return client.generate_structured(
        format_judge_prompt(query, retrieved, output),
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        response_schema=JudgeVerdict,
        replay_mode=replay_mode,
    )
