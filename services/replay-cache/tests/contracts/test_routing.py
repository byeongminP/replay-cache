from __future__ import annotations

import json

import pytest

BASE = "https://upstream.example"


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/v1beta/models/gemini-x:generateContent", BASE + "/v1beta/models/gemini-x:generateContent"),
        ("/v1beta/models/gemini-x:generateContent?key=abc&alt=json", BASE + "/v1beta/models/gemini-x:generateContent?key=abc&alt=json"),
        ("/v1beta/models/gemini-x:streamGenerateContent?alt=sse", BASE + "/v1beta/models/gemini-x:streamGenerateContent?alt=sse"),
        ("/v1beta/models", BASE + "/v1beta/models"),
        ("/v1beta/openai/chat/completions", BASE + "/v1beta/openai/chat/completions"),
        ("/v1beta/models/m:embedContent", BASE + "/v1beta/models/m:embedContent"),
    ],
)
def test_v1beta_paths_pass_through_unchanged(path, expected):
    from replay_cache.routing import resolve_upstream

    assert resolve_upstream(path, BASE) == expected


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/v1/chat/completions", BASE + "/v1beta/openai/chat/completions"),
        ("/v1/embeddings", BASE + "/v1beta/openai/embeddings"),
        ("/v1/chat/completions?foo=1", BASE + "/v1beta/openai/chat/completions?foo=1"),
        ("/v1/embeddings?a=b&c=d", BASE + "/v1beta/openai/embeddings?a=b&c=d"),
    ],
)
def test_openai_compatible_paths_are_mapped_with_query_preserved(path, expected):
    from replay_cache.routing import resolve_upstream

    assert resolve_upstream(path, BASE) == expected


@pytest.mark.parametrize(
    "path",
    [
        "/v1/models/x:generateContent",
        "/v1/models/gemini-x:streamGenerateContent?alt=sse",
        "/v1/models",
        "/v1/completions",
        "/v1/chat/completions/",
        "/v1/chat/completions/extra",
        "/v1/chat/completionsx",
        "/v1/embeddingsx",
        "/v1/embeddings/1",
        "/v2/chat/completions",
        "/foo",
        "/",
        "",
        "/__replay/health",
        "/health",
    ],
)
def test_unknown_paths_are_unroutable(path):
    from replay_cache.routing import resolve_upstream

    assert resolve_upstream(path, BASE) is None


@pytest.mark.parametrize("base", ["https://upstream.example/", "http://127.0.0.1:9999/"])
def test_trailing_slash_on_upstream_base_is_ignored(base):
    from replay_cache.routing import resolve_upstream

    bare = base.rstrip("/")
    assert resolve_upstream("/v1beta/models/m:generateContent", base) == bare + "/v1beta/models/m:generateContent"
    assert resolve_upstream("/v1/chat/completions?x=1", base) == bare + "/v1beta/openai/chat/completions?x=1"
    assert resolve_upstream("/v1/embeddings", base) == bare + "/v1beta/openai/embeddings"
    assert "//v1" not in resolve_upstream("/v1beta/x", base).split("://", 1)[1]


def test_base_with_and_without_trailing_slash_resolve_identically():
    from replay_cache.routing import resolve_upstream

    for path in ("/v1beta/models/m:generateContent?a=1", "/v1/embeddings"):
        assert resolve_upstream(path, BASE) == resolve_upstream(path, BASE + "/")


def _body(**kw) -> bytes:
    return json.dumps(kw).encode()


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1beta/models/m:streamGenerateContent", b""),
        ("/v1beta/models/m:streamGenerateContent?alt=json", b"{}"),
        ("/v1beta/models/m:generateContent?alt=sse", b""),
        ("/v1beta/models/m:generateContent?key=k&alt=sse", b"{}"),
        ("/v1beta/models/m:generateContent?alt=sse&key=k", b"{}"),
        ("/v1/chat/completions", _body(model="m", stream=True)),
        ("/v1/chat/completions", b'{"stream": true, "model": "m"}'),
        ("/v1beta/models/m:generateContent", _body(stream=True, user="u")),
    ],
)
def test_is_streaming_triggers(path, body):
    from replay_cache.routing import is_streaming

    assert is_streaming(path, body) is True


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1beta/models/m:generateContent", _body(contents=[])),
        ("/v1beta/models/m:generateContent", b""),
        ("/v1beta/models/m:generateContent?alt=json", b"{}"),
        ("/v1beta/models/m:generateContent?key=sse", b"{}"),
        ("/v1/chat/completions", _body(model="m", stream=False)),
        ("/v1/chat/completions", _body(model="m", stream="true")),
        ("/v1/chat/completions", _body(model="m", stream=1)),
        ("/v1/chat/completions", _body(model="m", stream=None)),
        ("/v1/chat/completions", _body(model="m", stream_options={"include_usage": True})),
        ("/v1/chat/completions", _body(model="m", generationConfig={"stream": True})),
        ("/v1/chat/completions", b'[{"stream": true}]'),
        ("/v1/chat/completions", b"not json"),
        ("/v1/chat/completions", b"true"),
    ],
)
def test_is_streaming_false_for_non_streaming_requests(path, body):
    from replay_cache.routing import is_streaming

    assert is_streaming(path, body) is False
