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


def test_same_family_is_reloaded_and_adopted(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-100")
    target = _checkpoint(tmp_path, "step-200")
    calls: list[tuple[str, str]] = []

    class Result:
        drain_s = 1.25

    def fake_in_place(base_url, plan, *, weights_path, **kwargs):
        calls.append(("reload", weights_path))
        return Result()

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    monkeypatch.setattr(
        watch_module, "warmup_completion", lambda url, model, **kw: calls.append(("warm", model))
    )
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [True]
    assert outcomes[0].drain_s == 1.25
    assert watcher.current_model == str(target)
    assert calls == [("reload", str(target)), ("warm", "m")]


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

    class Result:
        drain_s = 0.5

    def fake_in_place(base_url, plan, *, weights_path, **kwargs):
        reloads.append(weights_path)
        return Result()

    def failing_warmup(url, model, **kwargs):
        raise watch_module.UpgradeError("engine produced no tokens")

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    monkeypatch.setattr(watch_module, "warmup_completion", failing_warmup)
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    watcher.poll()
    outcomes = watcher.poll()
    assert [o.applied for o in outcomes] == [False]
    assert "rollback restored" in outcomes[0].reason
    assert reloads == [str(target), str(tmp_path / "step-100")]
    assert watcher.current_model == str(tmp_path / "step-100")

    # The rejected checkpoint is not attempted again on the next poll.
    assert watcher.poll() == []


def test_watcher_never_moves_backwards(tmp_path, monkeypatch):
    _checkpoint(tmp_path, "step-0100")
    _checkpoint(tmp_path, "step-0101")

    class Result:
        drain_s = 2.7

    reloads: list[str] = []

    def fake_in_place(base_url, plan, *, weights_path, **kwargs):
        reloads.append(weights_path)
        return Result()

    monkeypatch.setattr(watch_module, "apply_in_place", fake_in_place)
    monkeypatch.setattr(watch_module, "warmup_completion", lambda *a, **k: None)
    watcher = CheckpointWatcher(
        tmp_path,
        current_model=str(tmp_path / "step-0100"),
        base_url="http://127.0.0.1:1",
        server_model="m",
    )
    for _ in range(4):
        watcher.poll()
    assert reloads == [str(tmp_path / "step-0101")]
