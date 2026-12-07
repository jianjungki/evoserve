"""Minimal OpenAI-compatible server for offline harness validation.

This is intentionally small and single-threaded. It exists only so the
backend, verifier, and receipt flow can be exercised without a GPU. It makes
no claim to be a model server.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class Handler(BaseHTTPRequestHandler):
    model = "offline-tiny"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/models"):
            self._send({"object": "list", "data": [{"id": self.model, "object": "model"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            self._send({"error": "invalid json"}, 400)
            return
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._send({"error": "not found"}, 404)
            return
        prompt = request.get("prompt")
        if prompt is None:
            messages = request.get("messages") or []
            prompt = messages[-1].get("content", "") if messages else ""
        prompt_tokens = max(1, len(str(prompt).split()))
        max_tokens = int(request.get("max_tokens") or 1)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max_tokens,
            "total_tokens": prompt_tokens + max_tokens,
        }
        text = "offline " * max(1, max_tokens)
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for index in range(max_tokens):
                time.sleep(0.002)
                chunk = {
                    "id": "cmpl-offline",
                    "object": "text_completion",
                    "model": self.model,
                    "choices": [{"index": 0, "text": "offline ", "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        time.sleep(0.001 * max_tokens)
        if self.path == "/v1/chat/completions":
            self._send(
                {
                    "id": "chatcmpl-offline",
                    "object": "chat.completion",
                    "model": self.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": usage,
                }
            )
        else:
            self._send(
                {
                    "id": "cmpl-offline",
                    "object": "text_completion",
                    "model": self.model,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                    "usage": usage,
                }
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="offline-tiny")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    Handler.model = args.model
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"offline server on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
