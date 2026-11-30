from __future__ import annotations

import copy
from typing import Any

import pytest

QUERY = "What is the Zorblax rollback window?"
ANSWER = "ANSWER-MARKER: the rollback window is 14 days."
QUOTE = "QUOTE-MARKER-14-days"

BANNED_TOKENS = ["relevant_doc_ids", "forbidden_", "reference_answer", "expected_abstain"]


def _retrieved():
    from workbench.models import RetrievedChunk

    return [
        RetrievedChunk(
            chunk_id="doc-zeta-c0",
            doc_id="doc-zeta",
            tenant_id="alice",
            content="CONTENT-ONE: Zorblax rollbacks are allowed for fourteen days.",
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="doc-eta-c3",
            doc_id="doc-eta",
            tenant_id="alice",
            content="CONTENT-TWO: Approvals are logged by the platform team.",
            score=0.4,
        ),
    ]


def _output():
    from workbench.models import StructuredAnswer

    return StructuredAnswer(
        answer=ANSWER,
        abstained=False,
        citations=[{"doc_id": "doc-zeta", "chunk_id": "doc-zeta-c0", "quote": QUOTE}],
    )


class FakeJudgeClient:

    def __init__(self, verdict=None, raises: Exception | None = None) -> None:
        from workbench.models import JudgeVerdict

        self.verdict = verdict or JudgeVerdict(faithful=True, abstention_correct=True, rationale="ok")
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    def generate_structured(self, prompt, *, system_instruction, response_schema, replay_mode="auto"):
        self.calls.append(
            {
                "prompt": prompt,
                "system_instruction": system_instruction,
                "response_schema": response_schema,
                "replay_mode": replay_mode,
            }
        )
        if self.raises is not None:
            raise self.raises
        return self.verdict

    def embed_text(self, text, *, task_type="RETRIEVAL_QUERY", replay_mode="auto"):
        raise AssertionError("the judge must not embed")

    def close(self) -> None:
        pass


def _request_text(call: dict[str, Any]) -> str:
    return call["system_instruction"] + "\n" + call["prompt"]


def test_s4_2_judge_request_contains_query_context_answer_and_citations():
    from workbench.eval_harness.judge import judge_response

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output())

    (call,) = client.calls
    prompt = call["prompt"]
    assert QUERY in prompt
    for chunk in _retrieved():
        assert chunk.chunk_id in prompt
        assert chunk.doc_id in prompt
        assert chunk.content in prompt
    assert ANSWER in prompt
    assert QUOTE in prompt
    assert "doc-zeta" in prompt and "doc-zeta-c0" in prompt


def test_s4_2_judge_uses_the_fixed_system_instruction_and_verdict_schema():
    from workbench.eval_harness.judge import JUDGE_SYSTEM_INSTRUCTION, judge_response
    from workbench.models import JudgeVerdict

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output())

    (call,) = client.calls
    assert call["system_instruction"] == JUDGE_SYSTEM_INSTRUCTION
    assert call["response_schema"] is JudgeVerdict


def test_s4_2_judge_returns_the_verdict_from_the_client():
    from workbench.eval_harness.judge import judge_response
    from workbench.models import JudgeVerdict

    verdict = JudgeVerdict(faithful=False, abstention_correct=False, rationale="unsupported claim")
    client = FakeJudgeClient(verdict=verdict)
    assert judge_response(client, QUERY, _retrieved(), _output()) == verdict


@pytest.mark.parametrize("token", BANNED_TOKENS)
def test_s4_2_judge_request_never_mentions_label_fields(token):
    from workbench.eval_harness.judge import judge_response

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output())

    (call,) = client.calls
    assert token not in _request_text(call)


@pytest.mark.parametrize("token", BANNED_TOKENS)
def test_s4_2_fixed_instruction_and_prompt_helper_never_mention_label_fields(token):
    from workbench.eval_harness.judge import JUDGE_SYSTEM_INSTRUCTION, format_judge_prompt

    assert token not in JUDGE_SYSTEM_INSTRUCTION
    assert token not in format_judge_prompt(QUERY, _retrieved(), _output())


def test_s4_2_judge_defaults_to_replay_mode():
    from workbench.eval_harness.judge import judge_response

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output())
    assert client.calls[0]["replay_mode"] == "replay"


@pytest.mark.parametrize("mode", ["auto", "replay", "refresh", "bypass"])
def test_s4_2_judge_passes_the_given_replay_mode_to_the_client(mode):
    from workbench.eval_harness.judge import judge_response

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output(), replay_mode=mode)
    assert [c["replay_mode"] for c in client.calls] == [mode]


def test_s4_2_replay_miss_from_the_client_raises_replay_miss_error():
    from workbench.eval_harness.judge import judge_response
    from workbench.llm import ReplayMissError

    client = FakeJudgeClient(raises=ReplayMissError('{"cache_key": "k", "path": "/p"}'))
    with pytest.raises(ReplayMissError) as info:
        judge_response(client, QUERY, _retrieved(), _output(), replay_mode="replay")
    assert info.value.detail == '{"cache_key": "k", "path": "/p"}'


def test_s4_2_format_judge_prompt_is_deterministic():
    from workbench.eval_harness.judge import format_judge_prompt

    first = format_judge_prompt(QUERY, _retrieved(), _output())
    second = format_judge_prompt(QUERY, _retrieved(), _output())
    assert isinstance(first, str)
    assert first == second


def test_s4_2_format_judge_prompt_is_equal_for_equal_inputs_that_are_distinct_objects():
    from workbench.eval_harness.judge import format_judge_prompt

    retrieved, output = _retrieved(), _output()
    assert format_judge_prompt(QUERY, retrieved, output) == format_judge_prompt(
        QUERY, copy.deepcopy(retrieved), copy.deepcopy(output)
    )


def test_s4_2_format_judge_prompt_accepts_a_tuple_of_chunks():
    from workbench.eval_harness.judge import format_judge_prompt

    retrieved = _retrieved()
    assert format_judge_prompt(QUERY, tuple(retrieved), _output()) == format_judge_prompt(QUERY, retrieved, _output())


def test_s4_2_format_judge_prompt_depends_on_each_input():
    from workbench.eval_harness.judge import format_judge_prompt

    base = format_judge_prompt(QUERY, _retrieved(), _output())
    other_output = _output().model_copy(update={"answer": "A different answer."})
    assert format_judge_prompt(QUERY + " (changed)", _retrieved(), _output()) != base
    assert format_judge_prompt(QUERY, _retrieved()[:1], _output()) != base
    assert format_judge_prompt(QUERY, _retrieved(), other_output) != base


def test_s4_2_judge_request_is_byte_identical_across_calls():
    from workbench.eval_harness.judge import judge_response

    client = FakeJudgeClient()
    judge_response(client, QUERY, _retrieved(), _output())
    judge_response(client, QUERY, _retrieved(), _output())
    assert client.calls[0] == client.calls[1]
