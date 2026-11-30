from __future__ import annotations

import json
import math
from typing import Any

import pytest

from support import DIMS, EMBED_MODEL, GEN_MODEL, PRECONDITION_412, StubGateway, find_key


def _gen_responder(path: str, body: Any) -> tuple[int, dict]:
    if path.startswith(f"/v1beta/models/{GEN_MODEL}:generateContent"):
        answer = {"answer": "stub answer", "abstained": False, "citations": []}
        return 200, {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": json.dumps(answer)}]}, "finishReason": "STOP"}
            ]
        }
    if f"/v1beta/models/{EMBED_MODEL}:" in path:
        values = [3.0, 4.0] + [0.0] * (DIMS - 2)
        return 200, {"embeddings": [{"values": values}], "embedding": {"values": values}}
    return 404, {"error": {"code": 404, "message": f"unexpected {path}"}}


def test_generate_structured_request_shape():
    from workbench.llm import GatewayLLMClient
    from workbench.models import StructuredAnswer

    with StubGateway(_gen_responder) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="test-key-gateway")
        try:
            out = client.generate_structured(
                "What is the forecast?",
                system_instruction="Answer from context only.",
                response_schema=StructuredAnswer,
                replay_mode="refresh",
            )
        finally:
            client.close()

    assert isinstance(out, StructuredAnswer)
    assert out.answer == "stub answer" and out.abstained is False and out.citations == []
    gen = [r for r in stub.requests if r[0].split("?")[0] == f"/v1beta/models/{GEN_MODEL}:generateContent"]
    assert gen, f"no generateContent call seen: {[r[0] for r in stub.requests]}"
    _, headers, body = gen[0]
    assert headers.get("x-goog-api-key") == "test-key-gateway"
    assert headers.get("x-replay-mode") == "refresh"
    assert body["generationConfig"]["temperature"] == 0.0


def test_embed_text_dims_and_normalization():
    from workbench.llm import GatewayLLMClient

    with StubGateway(_gen_responder) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="test-key-gateway", embed_dims=768)
        try:
            vec = client.embed_text("hello", replay_mode="bypass")
        finally:
            client.close()

    assert len(vec) == DIMS
    assert abs(math.hypot(*vec) - 1.0) < 1e-6
    assert abs(vec[0] - 0.6) < 1e-6 and abs(vec[1] - 0.8) < 1e-6

    emb = [r for r in stub.requests if f"/v1beta/models/{EMBED_MODEL}:" in r[0]]
    assert emb, f"no embedding call seen: {[r[0] for r in stub.requests]}"
    path, headers, body = emb[0]
    assert path.split("?")[0].endswith((":batchEmbedContents", ":embedContent"))
    assert headers.get("x-goog-api-key") == "test-key-gateway"
    assert headers.get("x-replay-mode") == "bypass"
    assert DIMS in find_key(body, "outputDimensionality"), f"output_dimensionality=768 not sent: {body}"


def test_http_412_raises_replay_miss():
    from workbench.llm import GatewayLLMClient, ReplayMissError
    from workbench.models import StructuredAnswer

    with StubGateway(lambda p, b: PRECONDITION_412) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="k")
        try:
            with pytest.raises(ReplayMissError) as gen_exc:
                client.generate_structured(
                    "q", system_instruction="s", response_schema=StructuredAnswer, replay_mode="replay"
                )
            with pytest.raises(ReplayMissError) as emb_exc:
                client.embed_text("q", replay_mode="replay")
        finally:
            client.close()

    assert gen_exc.value.status_code == 412 and emb_exc.value.status_code == 412
    assert isinstance(gen_exc.value.detail, str)
    assert len(stub.requests) >= 2
