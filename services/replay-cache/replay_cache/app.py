from __future__ import annotations

import dataclasses
import json
import threading
from pathlib import Path
from typing import Callable

from .config import Config
from .engine import CacheEngine
from .fixture import FixtureSource
from .gateway import Gateway
from .models import now_ms
from .request_log import RequestLog
from .server import make_server
from .upstream import UpstreamClient
from .wal import WriteAheadLog


class App:
    def __init__(self, server, engine, gateway: Gateway, request_log: RequestLog):
        self.server = server
        self.engine = engine
        self.gateway = gateway
        self.request_log = request_log
        self._serving = threading.Event()
        self._stop_lock = threading.Lock()
        self._stopped = False

    def serve_forever(self) -> None:
        self._serving.set()
        self.server.serve_forever()

    def shutdown(self) -> None:
        """Never call from the serving thread: server.shutdown() would deadlock."""
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        if self._serving.is_set():
            self.server.shutdown()
        self.server.server_close()
        self.engine.close()


def build_app(config: Config, *, engine=None, upstream=None, clock: Callable[[], int] | None = None) -> App:
    clock = clock or now_ms
    if engine is None:
        engine = CacheEngine(capacity=config.capacity, wal=WriteAheadLog(Path(config.wal_path)), clock=clock)
        report = engine.recover()
        print(json.dumps(dataclasses.asdict(report)), flush=True)
    upstream = upstream or UpstreamClient(config.upstream_timeout_s)
    request_log = RequestLog(config.request_log_size)
    gateway = Gateway(config, engine, upstream, request_log, clock=clock)
    fixture = FixtureSource(Path(config.fixture_path), clock) if config.fixture_path else None
    server = make_server(config, gateway, engine, request_log, fixture)
    return App(server, engine, gateway, request_log)
