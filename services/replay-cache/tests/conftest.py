from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SERVICE_DIR = TESTS_DIR.parent

for _p in (str(TESTS_DIR), str(SERVICE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from support import ServedApp, StubUpstream  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "primitives: needs the hand-written LRUCache/WriteAheadLog/CacheEngine")


@pytest.fixture
def serve():
    served: list[ServedApp] = []

    def _serve(app) -> ServedApp:
        s = ServedApp(app).start()
        served.append(s)
        return s

    yield _serve
    for s in reversed(served):
        s.stop()


@pytest.fixture
def stub_upstream():
    stubs: list[StubUpstream] = []

    def _make(responder=None, *, delay_s: float = 0.0) -> StubUpstream:
        stub = StubUpstream(responder, delay_s=delay_s)
        stub.__enter__()
        stubs.append(stub)
        return stub

    yield _make
    for stub in reversed(stubs):
        stub.__exit__(None, None, None)
