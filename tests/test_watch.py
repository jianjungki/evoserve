"""Checkpoint watching: readiness, ordering, refusal, and rollback."""

from __future__ import annotations

import json
import os

import pytest

from evoserve.serving import watch as watch_module
from evoserve.serving.watch import CheckpointWatcher, discover_checkpoints


CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 3584,
    "num_hidden_layers": 28,
    "vocab_size": 152064,
}


def _checkpoint(root, name, *, config=None, ready=True):
    folder = root / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config or CONFIG), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x")
    if ready:
        (folder / ".ready").touch()
    return folder


def test_checkpoints_are_ordered_and_only_directories_with_config(tmp_path):
    second = _checkpoint(tmp_path, "step-200")
    first = _checkpoint(tmp_path, "step-100")
    (tmp_path / "notes").mkdir()
    found = discover_checkpoints(tmp_path)
    assert found == [first, second]


def test_half_written_checkpoint_is_not_ready(tmp_path):
    _checkpoint(tmp_path, "step-100")
    _checkpoint(tmp_path, "step-300", ready=False)
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    # First poll only records the mtime; the second settles.
    assert watcher.poll() == []
    assert watcher.poll() == []


def test_incomplete_marker_wins_over_ready_marker(tmp_path):
    _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-300")
    (target / ".incomplete").touch()

    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    assert watcher.poll() == []
    assert watcher.poll() == []


def test_changed_directory_restarts_the_settle_count(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-100")
    _checkpoint(tmp_path, "step-200")
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        settle_polls=1,
    )
    watcher.poll()
    changed = tmp_path / "step-200" / "tensor.tmp"
    changed.write_bytes(b"y")
    # Filesystem timestamp granularity can hide a write that lands in the same
    # tick; move the mtime forward explicitly.
    stamp = (tmp_path / "step-200").stat().st_mtime + 10
    os.utime(changed, (stamp, stamp))
    assert watcher.poll() == []


@pytest.fixture
def live_version(monkeypatch):
    version = {"active": None}

    def update(base_url, plan, *, weight_version, validate, **kwargs):
        validate()
        version["active"] = weight_version
        return type("Result", (), {"drain_s": 0.5})()

    monkeypatch.setattr(watch_module, "apply_in_place", update)
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: version["active"])
    monkeypatch.setattr(
        watch_module, "set_weight_version",
        lambda base_url, value, **kwargs: version.update(active=value),
    )
    return version


def test_same_family_is_reloaded_and_adopted(tmp_path, monkeypatch, live_version):
    _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-200")
    calls: list[tuple[str, str]] = []

    class Result:
        drain_s = 1.25

    def fake_in_place(base_url, plan, *, weights_path, weight_version, validate, **kwargs):
        calls.append(("reload", weights_path))
        validate()
        live_version["active"] = weight_version
        return Result()

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    def fake_completion(url, model, prompt, **kwargs):
        calls.append(("decode", prompt))
        return {"text": "same", "token_ids": [1], "finish_reason": "length"}

    monkeypatch.setattr(watch_module, "greedy_completion", fake_completion)
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        validation_prompts=("probe",),
    )
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: None)
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [True]
    assert outcomes[0].drain_s == 1.25
    assert watcher.current_model == str(target)
    assert calls == [("decode", "probe"), ("reload", str(target)), ("decode", "probe")]


def test_model_update_may_change_greedy_output(tmp_path, monkeypatch, live_version):
    _checkpoint(tmp_path, "step-100")
    _checkpoint(tmp_path, "step-200")

    completions = iter(
        [
            {"text": "old output", "token_ids": [1, 2], "finish_reason": "length"},
            {"text": "new output", "token_ids": [1, 3], "finish_reason": "length"},
        ]
    )
    monkeypatch.setattr(watch_module, "greedy_completion", lambda *a, **k: next(completions))
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        validation_prompts=("probe",),
    )
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [True]
    assert outcomes[0].checks["engine_generates"] is True
    assert watcher.current_model == str(tmp_path / "step-200")


def test_geometry_change_is_refused_without_touching_the_server(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-100")
    other = dict(CONFIG, num_hidden_layers=36)
    _checkpoint(tmp_path, "step-0200-bigger", config=other)

    monkeypatch.setattr(
        watch_module, "apply_in_place", lambda *a, **k: pytest.fail("must not reload")
    )
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [False]
    assert outcomes[0].rung == "BLUE_GREEN"


def test_failed_verification_rolls_back_and_is_not_retried(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-200")
    reloads: list[str] = []
    active = {"version": "step-100"}

    def fake_in_place(base_url, plan, *, weights_path, validate, verify_rollback, **kwargs):
        reloads.append(weights_path)
        with pytest.raises(watch_module.UpgradeError):
            validate()
        active["version"] = "step-100"
        reloads.append(plan.current_model)
        verify_rollback()
        raise watch_module.WeightSwapError("candidate probe failed; rollback verified", restored=True)

    completions = iter(
        [
            {"text": "old", "token_ids": [1], "finish_reason": "length"},
            watch_module.UpgradeError("engine produced no tokens"),
            {"text": "old", "token_ids": [1], "finish_reason": "length"},
        ]
    )

    def failing_probe(url, model, prompt, **kwargs):
        sample = next(completions)
        if isinstance(sample, Exception):
            raise sample
        return sample

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    monkeypatch.setattr(watch_module, "greedy_completion", failing_probe)
    def read_version(*args, **kwargs):
        return active["version"]

    monkeypatch.setattr(watch_module, "read_weight_version", read_version)
    monkeypatch.setattr(
        watch_module, "set_weight_version",
        lambda base_url, version, **kwargs: active.update(version=version),
    )
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        validation_prompts=("probe",),
    )
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [False]
    assert "rollback verified" in outcomes[0].reason
    assert reloads == [str(target), str(tmp_path / "step-100")]
    assert watcher.current_model == str(tmp_path / "step-100")
    assert watcher.poll() == []
    resumed = CheckpointWatcher(
        tmp_path, current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1", server_model="m",
        validation_prompts=("probe",),
    )
    assert resumed.poll() == []


def test_failed_rollback_stops_watcher_in_degraded_state(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-100")
    _checkpoint(tmp_path, "step-200")
    reloads: list[str] = []
    active = {"version": None}

    def fake_in_place(base_url, plan, *, weights_path, validate, weight_version, **kwargs):
        reloads.append(weights_path)
        with pytest.raises(watch_module.UpgradeError):
            validate()
        active["version"] = weight_version
        reloads.append(plan.current_model)
        raise watch_module.WeightSwapError("rollback failed", restored=False)

    completions = iter(
        [
            {"text": "old", "token_ids": [1], "finish_reason": "length"},
            watch_module.UpgradeError("candidate engine unhealthy"),
        ]
    )
    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    def fail_candidate_probe(*args, **kwargs):
        result = next(completions)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(watch_module, "greedy_completion", fail_candidate_probe)
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: active["version"])
    monkeypatch.setattr(
        watch_module,
        "set_weight_version",
        lambda base_url, version, **kwargs: active.update(version=version),
    )
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        validation_prompts=("probe",),
    )
    watcher.poll()
    with pytest.raises(watch_module.WatchError, match="rollback failed"):
        watcher.poll()
    state = json.loads((tmp_path / ".evoserve-watch-state.json").read_text())
    assert state["status"] == "degraded"
    assert state["pending_checkpoint"] == str(tmp_path / "step-200")
    assert reloads == [str(tmp_path / "step-200"), str(tmp_path / "step-100")]
    resumed = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    with pytest.raises(watch_module.WatchError, match="state is degraded"):
        resumed.poll()


def test_completed_checkpoint_state_survives_watcher_restart(tmp_path, monkeypatch, live_version):
    _checkpoint(tmp_path, "step-100")
    _checkpoint(tmp_path, "step-200")

    monkeypatch.setattr(
        watch_module,
        "greedy_completion",
        lambda *a, **k: {"text": "ok", "token_ids": [1], "finish_reason": "length"},
    )
    first = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
        validation_prompts=("probe",),
    )
    first.poll()
    assert first.poll()[0].applied

    resumed = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    assert resumed.poll() == []
    assert resumed.current_model == str(tmp_path / "step-200")
    live_version["active"] = None
    with pytest.raises(watch_module.WatchError, match="live weight version differs"):
        resumed.poll()


def test_live_watcher_lease_blocks_a_second_instance(tmp_path):
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    other = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    with watcher._lease():
        with pytest.raises(watch_module.WatchError, match="another checkpoint watcher"):
            other.poll()
    assert other.poll() == []


def test_watcher_never_moves_backwards(tmp_path, monkeypatch, live_version):
    _checkpoint(tmp_path, "step-0100")
    _checkpoint(tmp_path, "step-0101")

    class Result:
        drain_s = 2.7

    reloads: list[str] = []

    def fake_in_place(base_url, plan, *, weights_path, weight_version, validate, **kwargs):
        reloads.append(weights_path)
        validate()
        live_version["active"] = weight_version
        return Result()

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    monkeypatch.setattr(
        watch_module,
        "greedy_completion",
        lambda *args, **kwargs: {"text": "same", "token_ids": [1], "finish_reason": "length"},
    )
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-0100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    for _ in range(4):
        watcher.poll()
    assert reloads == [str(tmp_path / "step-0101")]


def test_index_requires_all_named_shards_even_with_ready_marker(tmp_path):
    target = _checkpoint(tmp_path, "step-100")
    (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"head": "missing.safetensors"}}))
    assert not watch_module._checkpoint_ready(target)
    (target / "missing.safetensors").write_bytes(b"weights")
    assert watch_module._checkpoint_ready(target)


def test_interrupted_swap_is_recovered_on_watcher_restart(tmp_path, monkeypatch):
    start = _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-200")
    active = {"version": None}

    def set_version(base_url, version, **kwargs):
        active["version"] = version

    monkeypatch.setattr(watch_module, "set_weight_version", set_version)
    watcher = CheckpointWatcher(
        tmp_path, current_model=str(start), base_url="http://test", server_model="m",
        validation_prompts=("probe",),
    )
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: active["version"])
    monkeypatch.setattr(
        watch_module, "greedy_completion",
        lambda *a, **k: {
            "text": "candidate" if active["version"] == "step-200" else "known-good",
            "token_ids": [2] if active["version"] == "step-200" else [1],
        },
    )

    def interrupted(base_url, plan, *, weights_path, **kwargs):
        if weights_path.endswith("step-200"):
            active["version"] = "step-200"
        raise KeyboardInterrupt

    monkeypatch.setattr(watch_module, "apply_in_place", interrupted)
    watcher.poll()
    with pytest.raises(KeyboardInterrupt):
        watcher.poll()
    state = json.loads((tmp_path / ".evoserve-watch-state.json").read_text())
    assert state["status"] == "applying" and state["pending_checkpoint"] == str(target)
    assert state["active_version"] == "step-100"

    def recover(base_url, plan, *, weights_path, weight_version, validate, verify_rollback, **kwargs):
        assert weights_path == str(start) and plan.proposed_model == str(start)
        assert weight_version == "step-100"
        active["version"] = weight_version
        validate()
        verify_rollback()
        return type("Result", (), {"drain_s": 0.5})()

    monkeypatch.setattr(watch_module, "apply_in_place", recover)
    resumed = CheckpointWatcher(
        tmp_path, current_model=str(start), base_url="http://test", server_model="m",
        validation_prompts=("probe",),
    )
    assert resumed.poll() == []
    assert resumed.current_model == str(start)
    assert resumed._status == "healthy" and resumed._pending is None
    assert resumed._last_adoption.checks["recovered"] is True


def test_rejected_checkpoint_is_not_retried_after_watcher_restart(tmp_path, monkeypatch):
    start = _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-200")
    watcher = CheckpointWatcher(
        tmp_path, current_model=str(start), base_url="http://test", server_model="m",
        validation_prompts=("probe",),
    )
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: "step-100")
    monkeypatch.setattr(
        watch_module, "set_weight_version",
        lambda base_url, version, **kwargs: watch_module.read_weight_version(),
    )
    monkeypatch.setattr(
        watch_module, "greedy_completion",
        lambda *a, **k: {"text": "known-good", "token_ids": [1]},
    )

    def apply_candidate(base_url, plan, *, validate, verify_rollback, **kwargs):
        validate()
        verify_rollback()
        return type("Result", (), {"drain_s": 0.5})()

    monkeypatch.setattr(watch_module, "apply_in_place", apply_candidate)
    watcher.poll()
    assert watcher.poll()[0].applied
    assert watcher.current_model == str(target)
    monkeypatch.setattr(watch_module, "read_weight_version", lambda *a, **k: watcher._active_version)
    resumed = CheckpointWatcher(
        tmp_path, current_model=str(start), base_url="http://test", server_model="m",
        validation_prompts=("probe",),
    )
    monkeypatch.setattr(
        watch_module, "apply_in_place",
        lambda *a, **k: pytest.fail("must not retry an already adopted checkpoint"),
    )
    assert resumed.poll() == []
    assert resumed.current_model == str(target)
