"""The simulated user's server is only reused if it really serves the user model."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from toolsmith.eval import api_baseline


def _serve(status: int, body: dict[str, object]) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def servers() -> Iterator[dict[str, int]]:
    ours = _serve(200, {"data": [{"id": api_baseline.USER_MODEL}]})
    other = _serve(401, {"error": "Authentication credentials not found."})
    yield {"ours": ours.server_port, "other": other.server_port}
    ours.shutdown()
    other.shutdown()


def test_only_the_user_model_counts_as_our_server(servers: dict[str, int]) -> None:
    assert api_baseline.serves_user_model(servers["ours"])
    assert not api_baseline.serves_user_model(servers["other"])  # the 2026-12-22 failure


def test_a_port_held_by_another_program_is_skipped(
    servers: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_baseline, "USER_PORT", servers["other"])
    port = api_baseline.pick_user_port()
    assert port != servers["other"]
    monkeypatch.setattr(api_baseline, "USER_PORT", servers["ours"])
    assert api_baseline.pick_user_port() == servers["ours"]
    with pytest.raises(RuntimeError, match="another program"):
        api_baseline.start_user_server(api_baseline.ROOT, servers["other"])
