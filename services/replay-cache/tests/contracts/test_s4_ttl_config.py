from __future__ import annotations

import dataclasses

import pytest

from support import FakeClock, FakeUpstream, GEMINI_PATH, UPSTREAM_BASE, make_engine, make_request


def test_s4_5_unset_env_gives_3600():
    from replay_cache.config import load_config

    assert load_config({}).default_ttl_s == 3600


def test_s4_5_empty_env_value_gives_3600():
    from replay_cache.config import load_config

    assert load_config({"REPLAY_DEFAULT_TTL_S": ""}).default_ttl_s == 3600


def test_s4_5_env_sets_default_ttl_s():
    from replay_cache.config import load_config

    assert load_config({"REPLAY_DEFAULT_TTL_S": "315360000"}).default_ttl_s == 315_360_000


def test_s4_5_env_value_is_an_int():
    from replay_cache.config import load_config

    assert isinstance(load_config({"REPLAY_DEFAULT_TTL_S": "7200"}).default_ttl_s, int)


def test_s4_5_non_numeric_value_raises_value_error():
    from replay_cache.config import load_config

    with pytest.raises(ValueError):
        load_config({"REPLAY_DEFAULT_TTL_S": "abc"})


def test_s4_5_other_settings_are_unaffected_by_the_ttl_knob():
    from replay_cache.config import load_config

    base = load_config({})
    with_ttl = load_config({"REPLAY_DEFAULT_TTL_S": "42"})
    assert dataclasses.replace(with_ttl, default_ttl_s=base.default_ttl_s) == base


def test_s4_5_stored_entry_ttl_equals_configured_ttl():
    from replay_cache.config import load_config
    from replay_cache.gateway import Gateway
    from replay_cache.request_log import RequestLog

    ttl_s = 315_360_000
    config = dataclasses.replace(
        load_config({"REPLAY_DEFAULT_TTL_S": str(ttl_s)}),
        upstream_base=UPSTREAM_BASE,
        request_log_size=10,
    )
    clock = FakeClock()
    rig = make_engine(capacity=8, clock=clock)
    gateway = Gateway(config, rig.engine, FakeUpstream(), RequestLog(10), clock=clock)

    resp = gateway.handle(make_request("POST", GEMINI_PATH, mode="auto"))
    assert resp.status == 200

    (entry,) = rig.engine.snapshot()
    assert entry.expires_at_ms - entry.created_at_ms == ttl_s * 1000


def test_s4_5_stored_entry_ttl_is_3600s_when_unset():
    from replay_cache.config import load_config
    from replay_cache.gateway import Gateway
    from replay_cache.request_log import RequestLog

    config = dataclasses.replace(load_config({}), upstream_base=UPSTREAM_BASE, request_log_size=10)
    clock = FakeClock()
    rig = make_engine(capacity=8, clock=clock)
    gateway = Gateway(config, rig.engine, FakeUpstream(), RequestLog(10), clock=clock)

    gateway.handle(make_request("POST", GEMINI_PATH, mode="auto"))

    (entry,) = rig.engine.snapshot()
    assert entry.expires_at_ms - entry.created_at_ms == 3600 * 1000
