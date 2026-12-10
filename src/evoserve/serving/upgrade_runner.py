"""Apply live weight swaps and coordinate replica handoff."""

from __future__ import annotations

import dataclasses
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping

from .upgrade import Rung, UpgradePlan


class UpgradeError(RuntimeError):
    """A live upgrade could not be applied."""


class WeightSwapError(UpgradeError):
    def __init__(self, reason: str, *, restored: bool):
        super().__init__(reason)
        self.restored = restored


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
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise UpgradeError(f"{method} {path} failed: {error}") from error


@dataclasses.dataclass(frozen=True)
class InPlaceResult:
    plan: UpgradePlan
    pause_s: float
    reload_s: float
    resume_s: float
    drain_s: float
    weight_version_match: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": "in_place",
            "plan": self.plan.to_dict(),
            "pause_s": round(self.pause_s, 3),
            "reload_s": round(self.reload_s, 3),
            "resume_s": round(self.resume_s, 3),
            "drain_s": round(self.drain_s, 3),
            "weight_version_match": self.weight_version_match,
        }


def read_weight_version(base_url: str, *, timeout: float) -> str | None:
    info = _request(base_url, "/weight_info", method="GET", timeout=timeout)
    if not isinstance(info, dict) or "weight_version" not in info:
        raise UpgradeError("invalid response from /weight_info")
    version = info["weight_version"]
    if version is not None and not isinstance(version, str):
        raise UpgradeError("invalid weight version in /weight_info")
    return version


def set_weight_version(base_url: str, version: str, *, timeout: float) -> None:
    _request(base_url, "/update_weight_version", payload={"new_version": version}, timeout=timeout)
    if read_weight_version(base_url, timeout=timeout) != version:
        raise UpgradeError(f"active weight version does not match {version!r}")


def apply_in_place(
    base_url: str,
    plan: UpgradePlan,
    *,
    weights_path: str,
    weight_version: str | None = None,
    pause_mode: str = "keep",
    timeout: float = 600.0,
    validate: Callable[[], None] | None = None,
    verify_rollback: Callable[[], None] | None = None,
) -> InPlaceResult:
    """Reload while paused. Resume after a successful swap or restoration."""

    if plan.rung is not Rung.WEIGHT_SWAP:
        raise UpgradeError(f"plan rung {plan.rung.name} is not an in-place weight swap")
    if not weights_path or not plan.current_model or not plan.proposed_model:
        raise UpgradeError("the verified candidate and current checkpoint paths are required")
    if Path(weights_path).resolve() != Path(plan.proposed_model).resolve():
        raise UpgradeError("weights_path differs from the planned checkpoint")

    def pause() -> None:
        _request(base_url, f"/pause?mode={pause_mode}&clear_cache=true", timeout=timeout)

    def reload(path: str) -> None:
        _request(base_url, "/collective_rpc", payload={
            "method": "reload_weights", "kwargs": {"weights_path": path},
        }, timeout=timeout)

    def resume() -> None:
        _request(base_url, "/resume", timeout=timeout)

    def set_version(version: str) -> None:
        set_weight_version(base_url, version, timeout=timeout)

    previous_version = None
    if weight_version is not None:
        previous_version = read_weight_version(base_url, timeout=timeout) or Path(plan.current_model).name

    started = time.monotonic()
    try:
        pause()
    except UpgradeError as error:
        raise WeightSwapError(f"pause failed, engine state is uncertain: {error}", restored=False) from error
    pause_end = time.monotonic()
    paused = True
    try:
        reload(str(weights_path))
        reload_end = time.monotonic()
        if weight_version is not None:
            set_version(weight_version)
        resume_start = time.monotonic()
        paused = False
        resume()
        resume_end = time.monotonic()
        if validate is not None:
            validate()
    except UpgradeError as error:
        try:
            if not paused:
                pause()
            reload(plan.current_model)
            if previous_version is not None:
                set_version(previous_version)
            resume_start = time.monotonic()
            resume()
            resume_end = time.monotonic()
            if verify_rollback is not None:
                try:
                    verify_rollback()
                except UpgradeError:
                    try:
                        pause()
                    except UpgradeError as pause_error:
                        raise UpgradeError(
                            f"queue could not be held after failed rollback verification: {pause_error}"
                        ) from pause_error
                    raise
        except UpgradeError as rollback_error:
            raise WeightSwapError(f"{error}; rollback failed: {rollback_error}", restored=False) from error
        raise WeightSwapError(f"{error}; rollback verified", restored=True) from error
    return InPlaceResult(
        plan=plan,
        pause_s=pause_end - started,
        reload_s=reload_end - pause_end,
        resume_s=resume_end - resume_start,
        drain_s=resume_end - started,
        weight_version_match=True if weight_version is not None else None,
    )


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

    return greedy_completion(base_url, model, "Hello", max_tokens=8, timeout=timeout)


def greedy_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 32,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Generate a deterministic completion and return its output for auditing."""

    result = _request(
        base_url,
        "/v1/completions",
        payload={
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 0,
            "top_p": 1,
            "stream": False,
            "return_token_ids": True,
        },
        timeout=timeout,
    )
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise UpgradeError("completion response has no choice")
    choice = choices[0]
    token_ids = choice.get("token_ids")
    if (
        not isinstance(token_ids, list)
        or not token_ids
        or len(token_ids) > max_tokens
        or any(type(token) is not int or token < 0 for token in token_ids)
    ):
        raise UpgradeError("completion response has invalid generated token IDs")
    if not isinstance(choice.get("text"), str) or choice.get("finish_reason") not in ("stop", "length"):
        raise UpgradeError("completion response did not finish generation normally")
    return {
        "text": choice["text"],
        "token_ids": token_ids,
        "finish_reason": choice["finish_reason"],
    }


def swap_model_in_place(
    base_url: str,
    current_model: str,
    proposed_model: str,
    *,
    served_model_name: str | None = None,
    weight_version: str | None = None,
    validation_prompt: str = "The capital of France is",
    validation_tokens: int = 24,
    pause_mode: str = "keep",
    timeout: float = 600.0,
    require_output_stable: bool = False,
) -> dict[str, Any]:
    """One-call in-place swap: plan, pre-probe, reload, validate, post-probe.

    The pre-probe token IDs are the rollback reference. The post-probe
    records whether generation actually changed, which an RL checkpoint
    should and a hotfix usually should not. ``require_output_stable``
    treats an output change as a failure, which makes ``apply_in_place``
    reload the previous checkpoint before resuming.
    """
    from .upgrade import plan_upgrade

    plan = plan_upgrade(
        None,
        None,
        current_model=current_model,
        proposed_model=proposed_model,
        remote=True,
    )
    if plan.rung is not Rung.WEIGHT_SWAP:
        raise UpgradeError(
            f"change from {current_model!r} to {proposed_model!r} is classified as "
            f"{plan.rung.name}, not WEIGHT_SWAP; use the appropriate upgrade path"
        )

    model_alias = served_model_name or plan.current_model

    def probe() -> list[int]:
        result = greedy_completion(
            base_url,
            model_alias,
            validation_prompt,
            max_tokens=validation_tokens,
            timeout=timeout,
        )
        return list(result["token_ids"])

    pre_token_ids = probe()

    def validate() -> None:
        post = probe()
        if require_output_stable and post != pre_token_ids:
            raise UpgradeError(
                f"output changed after reload (require_output_stable): "
                f"expected {pre_token_ids}, got {post}"
            )

    def verify_rollback() -> None:
        restored = probe()
        if restored != pre_token_ids:
            raise UpgradeError(
                f"rollback did not restore pre-swap output: "
                f"expected {pre_token_ids}, got {restored}"
            )

    in_place = apply_in_place(
        base_url,
        plan,
        weights_path=proposed_model,
        weight_version=weight_version,
        pause_mode=pause_mode,
        timeout=timeout,
        validate=validate,
        verify_rollback=verify_rollback,
    )

    try:
        post_token_ids = probe()
        output_changed = post_token_ids != pre_token_ids
    except UpgradeError:
        post_token_ids = None
        output_changed = True

    return {
        "strategy": "swap_model_in_place",
        "plan": plan.to_dict(),
        "in_place": in_place.to_dict(),
        "pre_token_ids": pre_token_ids,
        "post_token_ids": post_token_ids,
        "output_changed": output_changed,
    }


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


