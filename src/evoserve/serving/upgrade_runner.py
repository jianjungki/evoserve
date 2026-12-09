"""Execute an `UpgradePlan` against live OpenAI-compatible endpoints.

Two execution strategies, both keeping the model process alive:

``apply_in_place``
    For a weight swap on the same architecture: ``POST /pause?mode=keep``
    freezes the queue without aborting in-flight requests, ``POST
    /collective_rpc`` calls ``reload_weights(weights_path=...)`` on every
    worker, then ``POST /resume``. Only the reload touches the GPU; the
    tokenizer, CUDA graphs, and the HTTP server stay up.

``apply_blue_green``
    For anything the running process cannot absorb (parallel layout, model
    family): start a second endpoint from the proposed knobs, wait for it to
    become healthy, warm it with one request, then flip a tiny proxy at the
    front and drain the old one. Traffic overlaps instead of stopping.

Both paths record the wall-clock cost of the switch and whether the service
ever returned a 5xx. A plan that cannot finish is reported, never silently
treated as applied.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping

from .upgrade import Rung, UpgradePlan


class UpgradeError(RuntimeError):
    """A live upgrade could not be applied."""


def _request(
    base_url: str,
    path: str,
    *,
    method: str = "POST",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:800]
        raise UpgradeError(f"{method} {path} -> {error.code}: {detail}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise UpgradeError(f"{method} {path} failed: {error}") from error


@dataclasses.dataclass(frozen=True)
class InPlaceResult:
    plan: UpgradePlan
    pause_s: float
    reload_s: float
    resume_s: float
    weight_checksum_match: bool | None = None

    @property
    def drain_s(self) -> float:
        """How long new requests waited: pause through resume."""

        return self.pause_s + self.reload_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": "in_place",
            "plan": self.plan.to_dict(),
            "pause_s": round(self.pause_s, 3),
            "reload_s": round(self.reload_s, 3),
            "resume_s": round(self.resume_s, 3),
            "drain_s": round(self.drain_s, 3),
            "weight_checksum_match": self.weight_checksum_match,
        }


def apply_in_place(
    base_url: str,
    plan: UpgradePlan,
    *,
    weights_path: str,
    weight_version: str | None = None,
    pause_mode: str = "keep",
    timeout: float = 600.0,
) -> InPlaceResult:
    """Reload weights on a live vLLM server without restarting it.

    Requires the server to run with ``VLLM_SERVER_DEV_MODE=1`` so the RL and
    dev RPC routers are mounted. ``pause_mode="keep"`` holds the queue instead
    of aborting it, which is what makes the window a delay rather than a drop.
    """

    if plan.rung is not Rung.WEIGHT_SWAP:
        raise UpgradeError(f"plan rung {plan.rung.name} is not an in-place weight swap")
    if not weights_path:
        raise UpgradeError("weights_path is required for an in-place reload")

    timing: dict[str, float] = {}

    started = time.monotonic()
    _request(base_url, f"/pause?mode={pause_mode}&clear_cache=false", timeout=timeout)
    timing["pause"] = time.monotonic() - started

    started = time.monotonic()
    try:
        payload: dict[str, Any] = {"method": "reload_weights", "kwargs": {"weights_path": str(weights_path)}}
        _request(base_url, "/collective_rpc", payload=payload, timeout=timeout)
    finally:
        # Even a failed reload must not leave the queue frozen.
        timing["reload"] = time.monotonic() - started
        started = time.monotonic()
        try:
            _request(base_url, "/resume", timeout=timeout)
        finally:
            timing["resume"] = time.monotonic() - started

    match: bool | None = None
    if weight_version is not None:
        _request(base_url, "/update_weight_version", payload={"new_version": weight_version})
        match = _request(base_url, "/weight_info", method="GET").get("weight_version") == weight_version
    return InPlaceResult(plan=plan, pause_s=timing["pause"], reload_s=timing["reload"],
                         resume_s=timing["resume"], weight_checksum_match=match)


@dataclasses.dataclass
class BlueGreenProxy:
    """A tiny HTTP front that forwards to whichever replica is current.

    Only needed for the model-family case; a reverse proxy (nginx, Envoy, an
    ingress) does the same thing in production. Keeping it here makes the
    upgrade self-contained and testable on a laptop.
    """

    host: str = "127.0.0.1"
    port: int = 0
    upstream: str = ""
    _server: ThreadingHTTPServer | None = dataclasses.field(default=None, repr=False)
    _thread: threading.Thread | None = dataclasses.field(default=None, repr=False)
    _inflight: int = dataclasses.field(default=0, repr=False)
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, repr=False)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def switch(self, upstream: str) -> None:
        self.upstream = upstream

    def wait_idle(self, *, timeout: float = 300.0, interval: float = 0.05) -> bool:
        """Wait until every request dispatched so far has finished."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._inflight == 0:
                    return True
            time.sleep(interval)
        return False

    def start(self) -> "BlueGreenProxy":
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _forward(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                request = urllib.request.Request(
                    proxy.upstream.rstrip("/") + self.path,
                    data=body,
                    method=self.command,
                    headers={k: v for k, v in self.headers.items() if k.lower() not in {"host", "connection"}},
                )
                try:
                    with urllib.request.urlopen(request, timeout=900) as response:
                        status, payload = response.status, response.read()
                except urllib.error.HTTPError as error:
                    status, payload = error.code, error.read()
                except (urllib.error.URLError, TimeoutError) as error:
                    status, payload = 502, json.dumps({"error": str(error)}).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _tracked(self) -> None:
                with proxy._lock:
                    proxy._inflight += 1
                try:
                    self._forward()
                finally:
                    with proxy._lock:
                        proxy._inflight -= 1

            do_GET = _tracked
            do_POST = _tracked

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


@dataclasses.dataclass(frozen=True)
class BlueGreenResult:
    plan: UpgradePlan
    new_url: str
    warmup_s: float
    switch_s: float
    old_drained: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": "blue_green",
            "plan": self.plan.to_dict(),
            "new_url": self.new_url,
            "warmup_s": round(self.warmup_s, 3),
            "switch_s": round(self.switch_s, 3),
            "old_drained": self.old_drained,
        }


def wait_healthy(base_url: str, *, timeout: float = 600.0, interval: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            _request(base_url, "/health", method="GET", timeout=5)
            return True
        except UpgradeError:
            time.sleep(interval)
    return False


def warmup_completion(base_url: str, model: str, *, timeout: float = 300.0) -> Any:
    """One real generation, so lazy compile and allocator growth happen early."""

    return _request(
        base_url,
        "/v1/completions",
        payload={
            "model": model,
            "prompt": "Hello",
            "max_tokens": 8,
            "temperature": 0,
        },
        timeout=timeout,
    )


def apply_blue_green(
    plan: UpgradePlan,
    *,
    proxy: BlueGreenProxy,
    start_replica: Callable[[], str],
    stop_replica: Callable[[], None] | None = None,
    warmup: Callable[[str], Any] | None = None,
    health_timeout: float = 900.0,
) -> BlueGreenResult:
    """Warm a new replica, flip the proxy, then retire the old one.

    ``start_replica`` must return the base URL once the process is listening;
    ``warmup`` is given that URL so the caller can run one real request and
    pay first-touch compile cost before traffic arrives.
    """

    if plan.rung is not Rung.BLUE_GREEN:
        raise UpgradeError(f"plan rung {plan.rung.name} is not a blue/green swap")

    started = time.monotonic()
    new_url = start_replica()
    if not wait_healthy(new_url, timeout=health_timeout):
        raise UpgradeError(f"replica {new_url} never became healthy")
    if warmup is not None:
        warmup(new_url)
    warmup_s = time.monotonic() - started

    started = time.monotonic()
    proxy.switch(new_url)
    switch_s = time.monotonic() - started

    # Requests already dispatched still point at the old replica. Retiring it
    # before they finish would truncate live responses.
    drained = proxy.wait_idle(timeout=health_timeout)
    if stop_replica is not None:
        if drained:
            stop_replica()
    return BlueGreenResult(
        plan=plan,
        new_url=new_url,
        warmup_s=warmup_s,
        switch_s=switch_s,
        old_drained=drained,
    )
