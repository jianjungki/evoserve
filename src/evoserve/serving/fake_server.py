"""Minimal OpenAI-compatible server for offline harness validation.

This is intentionally small and single-threaded. It exists only so the
backend, verifier, and receipt flow can be exercised without a GPU. It makes
no claim to be a model server.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


STATE: dict[str, Any] = {
    "weight_version": "0",
    "weights_path": "",
    "paused": False,
}
STATE_LOCK = threading.Lock()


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
        if self.path == "/weight_info":
            with STATE_LOCK:
                self._send({"weight_version": STATE["weight_version"], "weights_path": STATE["weights_path"]})
        elif self.path in ("/health", "/v1/models"):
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
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/pause":
            query = urllib.parse.parse_qs(parsed.query)
            mode = (query.get("mode") or ["abort"])[0]
            if mode not in ("abort", "wait", "keep"):
                self._send({"error": f"unknown pause mode {mode!r}"}, 400)
                return
            with STATE_LOCK:
                STATE["paused"] = True
            self._send({"status": "ok", "mode": mode})
            return
        if parsed.path == "/resume":
            with STATE_LOCK:
                STATE["paused"] = False
            self._send({"status": "ok"})
            return
        if parsed.path == "/update_weight_version":
            version = request.get("new_version")
            if not isinstance(version, str) or not version:
                self._send({"error": "new_version must be a non-empty string"}, 400)
                return
            with STATE_LOCK:
                STATE["weight_version"] = version
            self._send({"status": "ok"})
            return
        if parsed.path == "/collective_rpc":
            method = request.get("method")
            kwargs = request.get("kwargs") or {}
            if method != "reload_weights":
                self._send({"error": f"unsupported collective rpc {method!r}"}, 400)
                return
            weights_path = kwargs.get("weights_path")
            if not isinstance(weights_path, str) or not weights_path:
                self._send({"error": "weights_path must be a non-empty string"}, 400)
                return
            if not Path(weights_path).is_dir():
                self._send({"error": f"weights path not found: {weights_path}"}, 400)
                return
            with STATE_LOCK:
                STATE["weights_path"] = weights_path
                STATE["weight_version"] = Path(weights_path).name
            self._send({"status": "ok"})
            return
        if parsed.path not in ("/v1/completions", "/v1/chat/completions"):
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
        with STATE_LOCK:
            weight_version = STATE["weight_version"]
        version_seed = sum(ord(char) for char in weight_version)
        text = "offline " * max(1, max_tokens)
        token_ids = [
            (index + 1) * 7 + version_seed % 13
            for index in range(max(1, max_tokens))
        ]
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
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "finish_reason": "stop",
                            **({"token_ids": token_ids} if request.get("return_token_ids") else {}),
                        }
                    ],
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
    model_path = Path(args.model)
    if model_path.is_dir():
        with STATE_LOCK:
            STATE["weights_path"] = str(model_path.resolve())
            STATE["weight_version"] = model_path.name
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"offline server on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
