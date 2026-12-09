"""Planner and runner tests for live model upgrades."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evoserve.serving.upgrade import Rung, model_family, plan_upgrade, weight_version
from evoserve.serving.upgrade_runner import (
    BlueGreenProxy,
    UpgradeError,
    apply_blue_green,
    apply_in_place,
)


def test_model_family_ignores_a_version_suffix():
    assert model_family("/models/Qwen3.8-27B-FP8-v2") == "qwen3.8-27b-fp8"
    assert model_family("/models/Qwen3.8-27B-FP8-v3") == "qwen3.8-27b-fp8"
    assert model_family("qwen/Qwen3.8-27B-FP8") == "qwen3.8-27b-fp8"
    assert weight_version("/models/Qwen3.8-27B-FP8-v3") == "3"
    assert weight_version("/models/Qwen3.8-27B-FP8") == "0"


def test_local_checkpoints_are_identified_by_config_not_folder_name(tmp_path):
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "vocab_size": 152064,
        "torch_dtype": "bfloat16",
    }
    first = tmp_path / "sft-2026-12-01"
    second = tmp_path / "sft-2026-12-08"
    for folder in (first, second):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert model_family(first) == model_family(second)

    config["num_hidden_layers"] = 36
    (second / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert model_family(first) != model_family(second)


def test_same_config_under_different_names_is_a_weight_swap(tmp_path):
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "vocab_size": 152064,
    }
    for name in ("qwen-merged-step-100", "qwen-merged-step-200"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    plan = plan_upgrade({}, {}, current_model=tmp_path / "qwen-merged-step-100",
                        proposed_model=tmp_path / "qwen-merged-step-200")
    assert plan.rung is Rung.WEIGHT_SWAP


@pytest.mark.parametrize(
    ("before", "after", "rung"),
    [
        ({}, {}, Rung.NOOP),
        ({"max_num_seqs": 8}, {"max_num_seqs": 16}, Rung.BLUE_GREEN),
        ({"max_num_seqs": 8}, {"max_num_seqs": 8}, Rung.NOOP),
        ({"quantization": "fp8"}, {"quantization": "awq"}, Rung.RESTART_ONLY),
        ({"kv_cache_dtype": "auto"}, {"kv_cache_dtype": "fp8"}, Rung.BLUE_GREEN),
        ({"tensor_parallel_size": 1}, {"tensor_parallel_size": 2}, Rung.BLUE_GREEN),
        ({"enable_prefix_caching": False}, {"enable_prefix_caching": True}, Rung.BLUE_GREEN),
    ],
)
def test_rung_selection_for_remote_servers(before, after, rung):
    assert plan_upgrade(before, after).rung is rung


def test_in_process_scheduler_knob_is_rung_one():
    plan = plan_upgrade(
        {"max_num_seqs": 8}, {"max_num_seqs": 16}, remote=False
    )
    assert plan.rung is Rung.HOT_KNOB
    assert plan.rung.needs_drain is False


def test_same_family_weight_swap_is_rung_two():
    plan = plan_upgrade(
        {"model": "/models/Qwen3.8-27B-FP8-v2"},
        {"model": "/models/Qwen3.8-27B-FP8-v3"},
    )
    assert plan.rung is Rung.WEIGHT_SWAP
    assert plan.reload == ("weights",)
    assert plan.recapture_graphs is False


def test_different_family_is_blue_green():
    plan = plan_upgrade(
        {"model": "/models/Qwen3.8-27B-FP8"},
        {"model": "/models/Qwen4-35B-A3B-FP8"},
    )
    assert plan.rung is Rung.BLUE_GREEN
    assert plan.reload == ("model",)
    assert plan.recapture_graphs is True


class _RecordingServer:
    """Accepts the dev routes and records the call order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict | None]] = []
        self.fail_rpc = False
        record = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _reply(self, payload: dict, status: int = 200) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length)) if length else None
                path = self.path.split("?")[0]
                record.calls.append((path, payload))
                if path == "/collective_rpc" and record.fail_rpc:
                    self._reply({"error": "reload failed"}, 500)
                elif path == "/weight_info":
                    self._reply({"weight_version": "9"})
                else:
                    self._reply({"status": "ok"})

            def do_GET(self):
                path = self.path.split("?")[0]
                record.calls.append((path, None))
                if path == "/weight_info":
                    self._reply({"weight_version": "9"})
                elif path == "/health":
                    self._reply({"status": "ok"})
                else:
                    self._reply({"error": "not found"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def test_in_place_pauses_reloads_and_resumes():
    server = _RecordingServer()
    try:
        plan = plan_upgrade(
            {"model": "/models/Qwen3.8-27B-FP8-v2"},
            {"model": "/models/Qwen3.8-27B-FP8-v3"},
        )
        result = apply_in_place(
            server.url,
            plan,
            weights_path="/models/Qwen3.8-27B-FP8-v3",
            weight_version="9",
        )
    finally:
        server.close()

    paths = [path for path, _ in server.calls]
    assert paths[0] == "/pause"
    assert "/collective_rpc" in paths
    assert paths.index("/resume") > paths.index("/collective_rpc")
    rpc = dict(server.calls)["/collective_rpc"]
    assert rpc["method"] == "reload_weights"
    assert rpc["kwargs"]["weights_path"] == "/models/Qwen3.8-27B-FP8-v3"
    assert result.weight_checksum_match is True
    assert result.drain_s >= 0.0


def test_in_place_resumes_even_when_reload_fails():
    server = _RecordingServer()
    server.fail_rpc = True
    try:
        plan = plan_upgrade(
            {"model": "/models/Qwen3.8-27B-FP8-v2"},
            {"model": "/models/Qwen3.8-27B-FP8-v3"},
        )
        with pytest.raises(UpgradeError):
            apply_in_place(server.url, plan, weights_path="/models/v3")
    finally:
        server.close()

    assert "/resume" in [path for path, _ in server.calls]


def test_in_place_rejects_a_plan_that_is_not_a_weight_swap():
    plan = plan_upgrade({"max_num_seqs": 8}, {"max_num_seqs": 16})
    with pytest.raises(UpgradeError, match="not an in-place"):
        apply_in_place("http://127.0.0.1:1", plan, weights_path="/models/x")


class _EchoServer:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        echo = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                body = json.dumps({"tag": echo.tag}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _get(url: str) -> dict:
    import urllib.request

    with urllib.request.urlopen(url + "/version", timeout=5) as response:
        return json.loads(response.read())


def test_blue_green_proxy_switches_traffic():
    blue = _EchoServer("blue")
    green = _EchoServer("green")
    proxy = BlueGreenProxy(upstream=blue.url).start()
    try:
        assert _get(proxy.url) == {"tag": "blue"}
        plan = plan_upgrade(
            {"model": "/models/old"}, {"model": "/models/new"}, remote=True
        )
        result = apply_blue_green(
            plan,
            proxy=proxy,
            start_replica=lambda: green.url,
        )
        assert _get(proxy.url) == {"tag": "green"}
        assert result.new_url == green.url
    finally:
        proxy.stop()
        blue.close()
        green.close()


def test_blue_green_waits_for_inflight_before_stopping_old():
    blue = _EchoServer("blue")
    proxy = BlueGreenProxy(upstream=blue.url).start()
    stopped: list[bool] = []
    try:
        plan = plan_upgrade({"model": "/a"}, {"model": "/b"}, remote=True)
        apply_blue_green(
            plan,
            proxy=proxy,
            start_replica=lambda: blue.url,
            stop_replica=lambda: stopped.append(True),
        )
    finally:
        proxy.stop()
        blue.close()
    assert stopped == [True]
