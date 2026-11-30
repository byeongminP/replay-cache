"""Regression: raw response_schema made genai emit additional_properties, which v1beta rejects (400); the stub cannot, so the body is asserted."""

from __future__ import annotations

import json
from typing import Any

import pytest

from support import GEN_MODEL, StubGateway, find_key

PAYLOADS = {
    "StructuredAnswer": {"answer": "a", "abstained": False, "citations": []},
    "JudgeVerdict": {"faithful": True, "abstention_correct": True, "rationale": "r"},
}


def _all_keys(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        return [k for k in obj] + [k for v in obj.values() for k in _all_keys(v)]
    if isinstance(obj, list):
        return [k for v in obj for k in _all_keys(v)]
    return []


def _generation_config(model_name: str) -> dict:
    from workbench import models
    from workbench.llm import GatewayLLMClient

    schema_cls = getattr(models, model_name)

    def responder(path: str, body: Any) -> tuple[int, dict]:
        if path.split("?")[0] == f"/v1beta/models/{GEN_MODEL}:generateContent":
            text = json.dumps(PAYLOADS[model_name])
            return 200, {
                "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]
            }
        return 404, {"error": {"code": 404, "message": f"unexpected {path}"}}

    with StubGateway(responder) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="test-key-wire")
        try:
            out = client.generate_structured(
                "q", system_instruction="s", response_schema=schema_cls, replay_mode="bypass"
            )
        finally:
            client.close()
    assert isinstance(out, schema_cls), "response text must be parsed into the requested model"
    gen = [r for r in stub.requests if r[0].split("?")[0] == f"/v1beta/models/{GEN_MODEL}:generateContent"]
    assert len(gen) == 1, [r[0] for r in stub.requests]
    return gen[0][2]["generationConfig"]


def _resolve(schema: dict, root: dict) -> dict:
    ref = schema.get("$ref")
    if ref is None:
        return schema
    node: Any = root
    for part in ref.removeprefix("#/").split("/"):
        node = node[part]
    return node


def _properties(schema: dict, root: dict) -> dict:
    return _resolve(schema, root)["properties"]


@pytest.mark.parametrize("model_name", ["StructuredAnswer", "JudgeVerdict"])
def test_wire_has_no_snake_case_additional_properties_and_no_legacy_response_schema(model_name):
    cfg = _generation_config(model_name)
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["temperature"] == 0.0
    assert "responseSchema" not in cfg, "legacy responseSchema must not be sent"
    assert find_key(cfg, "responseSchema") == [] and find_key(cfg, "response_schema") == []
    assert find_key(cfg, "additional_properties") == []
    offenders = [k for k in _all_keys(cfg) if "additional_properties" in k.lower() or "additional_properties_" in k]
    assert not offenders, f"snake_case keys on the wire: {offenders}"
    snake = [k for k in _all_keys(cfg) if "_" in k and k.lower().startswith("additional")]
    assert not snake, snake


def test_structured_answer_is_sent_as_raw_json_schema():
    cfg = _generation_config("StructuredAnswer")
    schema = cfg["responseJsonSchema"]
    assert isinstance(schema, dict)
    assert set(_properties(schema, schema)) == {"answer", "abstained", "citations"}
    citations = _resolve(_properties(schema, schema)["citations"], schema)
    assert citations["type"] == "array"
    item = _resolve(citations["items"], schema)
    assert set(_properties(item, schema)) == {"doc_id", "chunk_id", "quote"}


def test_judge_verdict_is_sent_as_raw_json_schema():
    cfg = _generation_config("JudgeVerdict")
    schema = cfg["responseJsonSchema"]
    assert set(_properties(schema, schema)) == {"faithful", "abstention_correct", "rationale"}
