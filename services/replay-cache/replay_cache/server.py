from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import Config
from .control import handle_control
from .gateway import Gateway, GatewayRequest, GatewayResponse, json_response
from .request_log import RequestLog

_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")


def make_server(config: Config, gateway: Gateway, engine, request_log: RequestLog, fixture=None) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "ReplayCache/0.1"

        def _serve(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._write(GatewayResponse(400, {"content-type": "application/json"}, b'{"error":"bad_content_length"}'))
                self.close_connection = True
                return
            body = self.rfile.read(length) if length > 0 else b""
            if self.path.startswith("/__replay/"):
                try:
                    resp = handle_control(
                        self.command,
                        self.path,
                        engine=engine,
                        request_log=request_log,
                        config=config,
                        headers={k.lower(): v for k, v in self.headers.items()},
                        fixture=fixture,
                    )
                except Exception as exc:  # noqa: BLE001 - report instead of dropping the connection
                    resp = json_response(500, {"error": "internal_error", "detail": repr(exc)})
            else:
                headers = {k.lower(): v for k, v in self.headers.items()}
                resp = gateway.handle(GatewayRequest(self.command, self.path, headers, body))
            self._write(resp)

        def _write(self, resp: GatewayResponse) -> None:
            try:
                self.send_response(resp.status)
                for name, value in resp.headers.items():
                    if name.lower() not in ("content-length", "transfer-encoding", "connection"):
                        self.send_header(name, value)
                if resp.stream is None:
                    self.send_header("Content-Length", str(len(resp.body)))
                    self.end_headers()
                    self.wfile.write(resp.body)
                else:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    for chunk in resp.stream:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception:  # upstream died mid-stream: drop the connection, the client sees a truncated body
                self.close_connection = True

        def log_message(self, format: str, *args) -> None:  # noqa: A002 - silence per-request stderr noise
            pass

    for method in _METHODS:
        setattr(Handler, f"do_{method}", Handler._serve)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128

    return Server((config.host, config.port), Handler)
