from __future__ import annotations

import signal
import sys
import threading

from .app import build_app
from .config import load_config


def main() -> int:
    config = load_config()
    app = build_app(config)
    stopper: list[threading.Thread] = []

    def request_shutdown(signum, frame) -> None:
        # server.shutdown() blocks until serve_forever() returns, so it must not run on the serving thread.
        t = threading.Thread(target=app.shutdown, daemon=True)
        t.start()
        stopper.append(t)

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    print(f"replay-cache listening on {config.host}:{app.server.server_address[1]}", file=sys.stderr, flush=True)
    app.serve_forever()
    for t in stopper:
        t.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
