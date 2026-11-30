from __future__ import annotations

import hashlib
import json
import re

import pytest

PATH = "/v1beta/models/gemini-x:generateContent"
KEY = "secret-api-key"


def _b(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


def _reference_key(api_key: str, path: str, body: bytes) -> str:
    dropped = {"user", "metadata", "store", "stream_options"}
    try:
        parsed = json.loads(body)
    except ValueError:  # includes JSONDecodeError and UnicodeDecodeError
        canonical_body = {"raw_sha256": hashlib.sha256(body).hexdigest()}
    else:
        if isinstance(parsed, dict):
            canonical_body = {k: v for k, v in parsed.items() if k not in dropped}
        else:
            canonical_body = parsed
    doc = {"api_key_hash": hashlib.sha256(api_key.encode("utf-8")).hexdigest(), "body": canonical_body, "path": path}
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


BASE = {
    "model": "gemini-x",
    "temperature": 0.2,
    "messages": [{"role": "user", "content": "hello"}],
}


def _key(body, *, api_key: str = KEY, path: str = PATH) -> str:
    from replay_cache.keys import cache_key

    raw = body if isinstance(body, bytes) else _b(body)
    return cache_key(api_key, path, raw)


def test_key_is_64_lowercase_hex():
    assert re.fullmatch(r"[0-9a-f]{64}", _key(BASE))


def test_key_is_deterministic():
    assert _key(BASE) == _key(dict(BASE))


def test_dropped_body_keys_constant():
    from replay_cache.keys import DROPPED_BODY_KEYS

    assert DROPPED_BODY_KEYS == frozenset({"user", "metadata", "store", "stream_options"})


@pytest.mark.parametrize(
    "api_key, path, body",
    [
        (KEY, PATH, BASE),
        (KEY, PATH + "?alt=sse", BASE),
        ("κλειδί-ключ", "/v1/chat/completions", {"model": "m", "messages": [{"content": "héllo ✓ 日本語"}]}),
        (KEY, PATH, {"user": "u", "metadata": {"a": 1}, "store": True, "stream_options": {}, "model": "m"}),
        (KEY, PATH, [1, 2, {"user": "kept"}]),
        (KEY, PATH, "just a string"),
        (KEY, PATH, 42),
        (KEY, PATH, None),
        (KEY, PATH, b""),
        (KEY, PATH, b"not json at all"),
        (KEY, PATH, b"{broken"),
        (KEY, PATH, b"\xff\xfe\x00 invalid utf-8"),
        (KEY, PATH, b"   "),
    ],
)
def test_key_matches_reference_canonical_form(api_key, path, body):
    raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    assert _key(raw, api_key=api_key, path=path) == _reference_key(api_key, path, raw)


@pytest.mark.parametrize(
    "field, value_a, value_b",
    [
        ("user", "alice", "bob"),
        ("metadata", {"trace": "1"}, {"trace": "2", "other": [1, 2]}),
        ("store", True, False),
        ("stream_options", {"include_usage": True}, {"include_usage": False}),
    ],
)
def test_key_ignores_each_dropped_top_level_field(field, value_a, value_b):
    without = _key(BASE)
    assert _key({**BASE, field: value_a}) == without
    assert _key({**BASE, field: value_b}) == without


def test_key_ignores_all_dropped_fields_together():
    noisy = {**BASE, "user": "u", "metadata": {"a": 1}, "store": True, "stream_options": {"include_usage": True}}
    assert _key(noisy) == _key(BASE)


def test_key_ignores_json_field_order_and_whitespace():
    a = b'{"model":"m","temperature":0.2,"messages":[{"role":"user","content":"hi"}]}'
    b = b'{\n  "messages": [ {"content": "hi", "role": "user"} ],\n  "temperature": 0.2,  "model": "m"\n}'
    assert _key(a) == _key(b)


def test_key_ignores_number_spelling_of_equal_values():
    assert _key(b'{"temperature":0.7}') == _key(b'{"temperature": 0.70}')


def test_key_is_order_independent_with_dropped_fields_interleaved():
    a = b'{"user":"u","model":"m","metadata":{"x":1},"temperature":0.1}'
    b = b'{"temperature":0.1,"metadata":{"x":2},"model":"m","user":"v"}'
    assert _key(a) == _key(b)


def test_key_sensitive_to_api_key():
    assert _key(BASE, api_key="key-1") != _key(BASE, api_key="key-2")


def test_key_sensitive_to_path():
    assert _key(BASE, path="/v1beta/models/a:generateContent") != _key(BASE, path="/v1beta/models/b:generateContent")


def test_key_sensitive_to_query_string():
    plain = _key(BASE, path=PATH)
    assert _key(BASE, path=PATH + "?alt=sse") != plain
    assert _key(BASE, path=PATH + "?alt=sse") != _key(BASE, path=PATH + "?alt=json")


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "gemini-y"},
        {"temperature": 0.9},
        {"messages": [{"role": "user", "content": "goodbye"}]},
        {"seed": 7},
        {"stream": True},
    ],
)
def test_key_sensitive_to_semantic_body_fields(changed):
    assert _key({**BASE, **changed}) != _key(BASE)


def test_key_sensitive_to_prompt_text_in_gemini_shape():
    a = {"contents": [{"parts": [{"text": "prompt one"}]}]}
    b = {"contents": [{"parts": [{"text": "prompt two"}]}]}
    assert _key(a) != _key(b)


def test_key_sensitive_to_nested_metadata_inside_messages():
    a = {**BASE, "messages": [{"role": "user", "content": "hello", "metadata": {"tag": "a"}}]}
    b = {**BASE, "messages": [{"role": "user", "content": "hello", "metadata": {"tag": "b"}}]}
    c = {**BASE, "messages": [{"role": "user", "content": "hello"}]}
    assert len({_key(a), _key(b), _key(c)}) == 3


@pytest.mark.parametrize("name", ["user", "metadata", "store", "stream_options"])
def test_key_sensitive_to_nested_fields_named_like_dropped_keys(name):
    a = {**BASE, "generationConfig": {name: "one"}}
    b = {**BASE, "generationConfig": {name: "two"}}
    assert _key(a) != _key(b)
    assert _key(a) != _key(BASE)


def test_non_object_json_is_keyed_by_value():
    assert _key(b"[1,2]") != _key(b"[1,3]")
    assert _key(b"[1,2]") == _key(b"[ 1, 2 ]")
    assert _key(b'"a"') != _key(b'"b"')
    assert _key(b"1") != _key(b"2")
    assert _key(b"null") != _key(b"{}")


def test_non_object_json_keeps_dropped_looking_keys_inside_arrays():
    assert _key(b'[{"user":"a"}]') != _key(b'[{"user":"b"}]')


def test_empty_body_uses_raw_hash_and_differs_from_other_bodies():
    empty = _key(b"")
    assert empty == _reference_key(KEY, PATH, b"")
    assert empty != _key(b"{}")
    assert empty != _key(b"null")
    assert empty != _key(b"not json")


def test_non_json_bodies_are_distinguished_by_raw_bytes():
    assert _key(b"not json") != _key(b"not jsoN")
    assert _key(b"not json") == _key(b"not json")
    assert _key(b"\xff\xfe") != _key(b"\xff\xfd")


def test_raw_bodies_are_still_sensitive_to_api_key_and_path():
    assert _key(b"raw", api_key="a") != _key(b"raw", api_key="b")
    assert _key(b"raw", path=PATH) != _key(b"raw", path=PATH + "?x=1")


def test_api_key_hash_is_sha256_hex_of_utf8():
    from replay_cache.keys import api_key_hash

    assert api_key_hash("abc") == hashlib.sha256(b"abc").hexdigest()
    assert api_key_hash("κλειδί") == hashlib.sha256("κλειδί".encode("utf-8")).hexdigest()
    assert api_key_hash("") == hashlib.sha256(b"").hexdigest()


def test_api_key_hash_distinguishes_keys_and_is_hex():
    from replay_cache.keys import api_key_hash

    assert api_key_hash("a") != api_key_hash("b")
    assert re.fullmatch(r"[0-9a-f]{64}", api_key_hash("anything"))
    assert "secret-api-key" not in api_key_hash("secret-api-key")
