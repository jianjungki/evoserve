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
    WeightSwapError,
    apply_blue_green,
    apply_in_place,
    swap_model_in_place,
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


def test_different_tokenizer_requires_a_new_process(tmp_path):
    first = tmp_path / "step-100"
    second = tmp_path / "step-200"
    for checkpoint in (first, second):
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type":"qwen3_5"}')
    (first / "tokenizer.json").write_text('{"vocab":{"old":0}}')
    (second / "tokenizer.json").write_text('{"vocab":{"new":0}}')
    assert plan_upgrade({}, {}, current_model=first, proposed_model=second).rung is Rung.BLUE_GREEN


@pytest.mark.parametrize(
    ("before", "after", "rung"),
    [
        ({}, {}, Rung.NOOP),
        ({"max_num_seqs": 8}, {"max_num_seqs": 16}, Rung.BLUE_GREEN),
        ({"max_num_seqs": 8}, {"max_num_seqs": 8}, Rung.NOOP),
        ({"quantization": "fp8"}, {"quantization": "awq"}, Rung.BLUE_GREEN),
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


def test_matching_names_alone_require_a_new_replica():
    plan = plan_upgrade(
        {"model": "/models/Qwen3.8-27B-FP8-v2"},
        {"model": "/models/Qwen3.8-27B-FP8-v3"},
    )
    assert plan.rung is Rung.BLUE_GREEN


@pytest.fixture
def swap_plan(tmp_path):
    current = tmp_path / "active"
    proposed = tmp_path / "candidate"
    for checkpoint in (current, proposed):
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{"model_type":"qwen3_5","text_config":{"head_dim":256}}')
    return plan_upgrade({}, {}, current_model=current, proposed_model=proposed)


def test_changed_launch_setting_requires_a_new_replica(swap_plan):
    plan = plan_upgrade(
        {"speculative_config": {"method": "dflash", "num_speculative_tokens": 4}},
        {"speculative_config": {"method": "dflash", "num_speculative_tokens": 2}},
        current_model=swap_plan.current_model, proposed_model=swap_plan.proposed_model,
    )
    assert plan.rung is Rung.BLUE_GREEN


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
        self.fail_weights = set()
        self.version = None
        self.pause_queries = []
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
                if path == "/pause":
                    record.pause_queries.append(self.path)
                if path == "/collective_rpc" and payload["kwargs"]["weights_path"] in record.fail_weights:
                    self._reply({"error": "reload failed"}, 500)
                else:
                    if path == "/update_weight_version":
                        record.version = payload["new_version"]
                    self._reply({"status": "ok"})

            def do_GET(self):
                path = self.path.split("?")[0]
                record.calls.append((path, None))
                if path == "/weight_info":
                    self._reply({"weight_version": record.version})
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


def test_in_place_pauses_reloads_and_resumes(swap_plan):
    server = _RecordingServer()
    try:
        result = apply_in_place(
            server.url,
            swap_plan,
            weights_path=swap_plan.proposed_model,
            weight_version="9",
        )
    finally:
        server.close()

    paths = [path for path, _ in server.calls]
    assert paths == ["/weight_info", "/pause", "/collective_rpc", "/update_weight_version", "/weight_info", "/resume"]
    assert server.pause_queries == ["/pause?mode=keep&clear_cache=true"]
    rpc = dict(server.calls)["/collective_rpc"]
    assert rpc["method"] == "reload_weights"
    assert rpc["kwargs"]["weights_path"] == swap_plan.proposed_model
    assert result.weight_version_match is True
    assert result.drain_s >= result.reload_s


@pytest.mark.parametrize("restore", [True, False])
def test_in_place_reloads_previous_weights_before_resuming(swap_plan, restore):
    server = _RecordingServer()
    server.fail_weights.add(swap_plan.proposed_model)
    if not restore:
        server.fail_weights.add(swap_plan.current_model)
    try:
        with pytest.raises(WeightSwapError) as error:
            apply_in_place(server.url, swap_plan, weights_path=swap_plan.proposed_model)
    finally:
        server.close()

    assert error.value.restored is restore
    assert [path for path, _ in server.calls] == ["/pause", "/collective_rpc", "/collective_rpc"] + (["/resume"] if restore else [])
    assert server.calls[2][1]["kwargs"]["weights_path"] == swap_plan.current_model


def test_in_place_rejects_unplanned_weights_path(swap_plan):
    with pytest.raises(UpgradeError, match="differs from the planned"):
        apply_in_place("http://127.0.0.1:1", swap_plan, weights_path=swap_plan.proposed_model + "-other")


def test_in_place_rejects_a_plan_that_is_not_a_weight_swap():
    plan = plan_upgrade({"max_num_seqs": 8}, {"max_num_seqs": 16})
    with pytest.raises(UpgradeError, match="not an in-place"):
        apply_in_place("http://127.0.0.1:1", plan, weights_path="/models/x")


def test_greedy_completion_requires_token_ids_for_exact_comparison():
    from evoserve.serving.upgrade_runner import greedy_completion

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"text": "ok", "token_ids": [1, 2], "finish_reason": "length"}]}
            ).encode()

    def request(url, timeout):
        return Response()

    from evoserve.serving import upgrade_runner

    old_request = upgrade_runner.urllib.request.urlopen
    upgrade_runner.urllib.request.urlopen = request
    try:
        assert greedy_completion("http://test", "m", "p")["token_ids"] == [1, 2]
    finally:
        upgrade_runner.urllib.request.urlopen = old_request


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


# ─── swap_model_in_place end-to-end tests ────────────────────────────────────

import sys as _sys
import subprocess as _subprocess
import socket as _socket
import time as _time
import urllib.request as _urlrequest
import urllib.error as _urlerror


def _start_fake_server(start_path: str) -> tuple[str, "_subprocess.Popen"]:
    """Start a real fake_server process; return (base_url, process)."""
    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    proc = _subprocess.Popen(
        [_sys.executable, "-m", "evoserve.serving.fake_server",
         "--model", start_path, "--host", "127.0.0.1", "--port", str(port)],
        stdout=_subprocess.PIPE, stderr=_subprocess.STDOUT, text=True,
    )
    deadline = _time.monotonic() + 10.0
    while _time.monotonic() < deadline:
        try:
            _urlrequest.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return f"http://127.0.0.1:{port}", proc
        except (_urlerror.URLError, OSError):
            _time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("fake_server did not start in time")


@pytest.fixture
def same_config_checkpoints(tmp_path):
    cfg = json.dumps({"model_type": "qwen2", "hidden_size": 128, "vocab_size": 1024})
    for name in ("step-100", "step-200"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(cfg, encoding="utf-8")
    return tmp_path / "step-100", tmp_path / "step-200"


def test_swap_model_in_place_success(same_config_checkpoints):
    current, proposed = same_config_checkpoints
    url, proc = _start_fake_server(str(current))
    try:
        result = swap_model_in_place(url, str(current), str(proposed))
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    assert result["strategy"] == "swap_model_in_place"
    assert result["plan"]["rung"] == int(Rung.WEIGHT_SWAP)
    assert result["in_place"]["drain_s"] >= result["in_place"]["reload_s"]
    assert isinstance(result["pre_token_ids"], list) and result["pre_token_ids"]
    assert isinstance(result["post_token_ids"], list) and result["post_token_ids"]
    # fake_server seeds token_ids from weight_version which changes on reload
    assert result["output_changed"] is True


def test_swap_model_in_place_raises_for_non_weight_swap(same_config_checkpoints, tmp_path):
    current, _ = same_config_checkpoints
    proposed = tmp_path / "other-arch"
    proposed.mkdir()
    (proposed / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "hidden_size": 256, "vocab_size": 1024}),
        encoding="utf-8",
    )
    with pytest.raises(UpgradeError, match="BLUE_GREEN"):
        swap_model_in_place("http://127.0.0.1:1", str(current), str(proposed))


def test_swap_model_in_place_rollback_on_stable_violation(same_config_checkpoints):
    current, proposed = same_config_checkpoints
    url, proc = _start_fake_server(str(current))
    try:
        # require_output_stable triggers rollback because fake_server changes
        # token_ids when weights_path changes (version_seed shifts).
        with pytest.raises(WeightSwapError) as exc_info:
            swap_model_in_place(
                url, str(current), str(proposed),
                require_output_stable=True,
            )
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    assert exc_info.value.restored is True
