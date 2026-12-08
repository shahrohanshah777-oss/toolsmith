"""A tiny OpenAI-compatible chat server for tests and smoke runs (stdlib only, no model).

It answers `POST /v1/chat/completions` by calling a policy function on the request messages. The
default policy calls `list_events` when the last message is from the user and contains "today",
and otherwise replies with text. This exercises the real HTTP client, request format and
tool-call parsing of the eval CLI without a GPU or API key.

    python -m toolsmith.eval.mock_server --port 8099
"""

from __future__ import annotations

import argparse
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Policy = Callable[[list[dict[str, Any]]], dict[str, Any]]


def default_policy(messages: list[dict[str, Any]]) -> dict[str, Any]:
    last = messages[-1]
    if last.get("role") == "user" and "today" in (last.get("content") or "").lower():
        args = {"date_range": {"start": "2026-12-08T00:00:00+01:00",
                               "end": "2026-12-09T00:00:00+01:00"}}  # fmt: skip
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {"name": "list_events", "arguments": json.dumps(args)},
                }
            ],
        }
    return {"role": "assistant", "content": "Done. Anything else?"}


def make_handler(policy: Policy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message = policy(body["messages"])
            reply = {
                "id": "mock",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "mock"),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def serve_in_thread(policy: Policy = default_policy, port: int = 0) -> ThreadingHTTPServer:
    """Start a server on a free port in a daemon thread; call `.shutdown()` when done."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(policy))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(default_policy)).serve_forever()


if __name__ == "__main__":
    main()
