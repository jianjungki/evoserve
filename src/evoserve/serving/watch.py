"""Adopt completed checkpoints and persist the outcome of each live rollout."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .upgrade import Rung, plan_upgrade
from .upgrade_runner import (
    UpgradeError,
    WeightSwapError,
    apply_in_place,
    greedy_completion,
    read_weight_version,
    set_weight_version,
)

DEFAULT_VALIDATION_PROMPTS = (
    "The capital of France is",
    "Explain why the sky appears blue in one sentence.",
    "2 + 2 =",
)


class WatchError(RuntimeError):
    """The watcher cannot continue safely."""


@dataclasses.dataclass(frozen=True)
class Adoption:
    """One checkpoint that was (or was refused as) an upgrade target."""

    path: str
    rung: str
    applied: bool
    drain_s: float | None = None
    reason: str = ""
    checks: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "rung": self.rung,
            "applied": self.applied,
            "drain_s": None if self.drain_s is None else round(self.drain_s, 3),
            "reason": self.reason,
            "checks": self.checks,
        }


def _checkpoint_ready(path: Path) -> bool:
    try:
        if (path / ".incomplete").exists():
            return False
        index = path / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            names = set(weight_map.values())
            return bool(names) and all(
                isinstance(name, str) and Path(name).name == name
                and (path / name).is_file() and (path / name).stat().st_size > 0
                for name in names
            )
        return (path / ".ready").is_file() and any(
            shard.is_file() and shard.stat().st_size > 0 for shard in path.glob("*.safetensors")
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _newest_mtime(path: Path) -> int:
    newest = path.stat().st_mtime_ns
    for child in path.iterdir():
        try:
            newest = max(newest, child.stat().st_mtime_ns)
        except OSError:
            continue
    return newest


def discover_checkpoints(root: Path) -> list[Path]:
    """Model directories under ``root``, in natural order (step-100 < step-200).

    Order comes from the name, not the mtime: a copied or symlinked checkpoint
    can have any timestamp, and adopting them out of order would roll the
    server backwards.
    """

    if not root.is_dir():
        return []
    found = [
        child
        for child in root.iterdir()
        if child.is_dir() and (child / "config.json").is_file()
    ]
    return sorted(found, key=lambda p: _natural_key(p.name))


def _natural_key(name: str) -> tuple:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    )


class CheckpointWatcher:
    """Poll a directory and reload the same-family checkpoints it finds."""

    def __init__(
        self,
        root: Path,
        *,
        current_model: str,
        base_url: str,
        server_model: str,
        poll_s: float = 30.0,
        settle_polls: int = 1,
        timeout: float = 1800.0,
        validation_prompts: tuple[str, ...] | None = None,
        validation_tokens: int = 32,
        rollout_id: str = "",
    ) -> None:
        if poll_s <= 0 or settle_polls < 1 or timeout <= 0 or validation_tokens < 1:
            raise ValueError("poll, settle-polls, timeout and validation-tokens must be positive")
        if not server_model:
            raise ValueError("server_model must be configured")
        self.root = Path(root)
        self.current_model = str(current_model)
        self.base_url = base_url.rstrip("/")
        self.server_model = server_model
        self.poll_s = poll_s
        self.settle_polls = settle_polls
        self.timeout = timeout
        self.validation_prompts = validation_prompts or DEFAULT_VALIDATION_PROMPTS
        self.validation_tokens = validation_tokens
        self.rollout_id = rollout_id or f"{time.time_ns():x}"
        self.adoptions: list[Adoption] = []
        self.rejected: dict[str, int] = {}
        self._seen_mtime: dict[str, int] = {}
        self._settled: dict[str, int] = {}
        self._active_version: str | None = None
        self._pending: str | None = None
        self._pending_version: str | None = None
        self._pending_probe_digest: str | None = None
        self._last_adoption: Adoption | None = None
        self._status = "healthy"
        self._lock_path = self.root / ".evoserve-watch.lock"
        self._state_path = self.root / ".evoserve-watch-state.json"

    def candidates(self) -> list[Path]:
        """Ready, stable checkpoints that are not the adopted one."""

        ready: list[Path] = []
        current = Path(self.current_model)
        current_key = (
            _natural_key(current.name)
            if current.parent.resolve() == self.root.resolve()
            else None
        )
        for path in discover_checkpoints(self.root):
            if path.resolve() == current.resolve() or not _checkpoint_ready(path):
                continue
            if current_key is not None and _natural_key(path.name) <= current_key:
                continue
            try:
                mtime = _newest_mtime(path)
            except OSError:
                continue
            previous_rejection = self.rejected.get(str(path))
            if previous_rejection is not None:
                if previous_rejection == mtime:
                    continue
                self.rejected.pop(str(path), None)
                self._settled.pop(str(path), None)
            if self._seen_mtime.get(str(path)) != mtime:
                # Something changed since the last poll; restart the countdown.
                self._seen_mtime[str(path)] = mtime
                self._settled[str(path)] = 0
                self.rejected.pop(str(path), None)
                continue
            self._settled[str(path)] = self._settled.get(str(path), 0) + 1
            if self._settled[str(path)] >= self.settle_polls:
                ready.append(path)
        return ready

    def poll(self) -> list[Adoption]:
        """Evaluate every candidate once, in order; return what happened."""

        with self._lease():
            self._load_state()
            if self._status == "applying":
                self._recover_interrupted_swap()
            return self._poll_locked()

    def _poll_locked(self) -> list[Adoption]:
        outcomes: list[Adoption] = []
        candidates = self.candidates()
        # Adopting every step would pay one stall per checkpoint. Only the
        # newest is worth adopting; the rest are already superseded.
        for superseded in candidates[:-1]:
            self.rejected[str(superseded)] = self._seen_mtime[str(superseded)]
            outcomes.append(
                Adoption(
                    path=str(superseded),
                    rung="WEIGHT_SWAP",
                    applied=False,
                    reason="superseded by a newer checkpoint in the same poll",
                )
            )
        for path in candidates[-1:]:
            plan = plan_upgrade(
                {},
                {},
                current_model=self.current_model,
                proposed_model=str(path),
            )
            if plan.rung is Rung.WEIGHT_SWAP:
                outcome = self._adopt(path, plan)
            else:
                outcome = Adoption(str(path), plan.rung.name, False, reason=plan.reason)
            if not outcome.applied:
                self.rejected[str(path)] = self._seen_mtime[str(path)]
            self._last_adoption = outcome
            if self._status == "healthy":
                self._pending = None
            self._persist_state()
            outcomes.append(outcome)
        self.adoptions.extend(outcomes)
        self._persist_state()
        if self._status == "degraded":
            raise WatchError(outcomes[-1].reason)
        return outcomes

    def _adopt(self, path: Path, plan: UpgradePlan) -> Adoption:
        try:
            reference = self._capture_outputs()
        except UpgradeError as error:
            raise WatchError(f"cannot probe the live checkpoint: {error}") from error

        def verify_rollback() -> None:
            if reference != self._capture_outputs():
                raise UpgradeError("restored output differs from the pre-reload probe")

        version = f"{path.name}@{time.time_ns()}"
        previous_version = self._active_version
        if previous_version is None:
            previous_version = read_weight_version(self.base_url, timeout=self.timeout) or Path(self.current_model).name
            set_weight_version(self.base_url, previous_version, timeout=self.timeout)
        prior_state = self._state_snapshot()
        if previous_version is not None:
            self._active_version = previous_version
        self._status = "applying"
        self._pending = str(path)
        self._pending_version = version
        self._pending_probe_digest = _probe_digest(reference)
        self._persist_state()
        try:
            result = apply_in_place(
                self.base_url,
                plan,
                weights_path=str(path),
                weight_version=version,
                timeout=self.timeout,
                validate=self._capture_outputs,
                verify_rollback=verify_rollback,
            )
        except WeightSwapError as error:
            self._status = "healthy" if error.restored else "degraded"
            if error.restored:
                self._active_version = previous_version
                self._pending = None
                self._pending_version = None
                self._pending_probe_digest = None
                self._seen_mtime[str(path)] = self._newest_time(path)
                self._settled[str(path)] = self.settle_polls
            else:
                self._pending = str(path)
                self._pending_version = version
                self._pending_probe_digest = _probe_digest(reference)
                self.rejected[str(path)] = self._newest_time(path)
            return Adoption(str(path), plan.rung.name, False, reason=str(error), checks={
                "rollback_output_match": error.restored,
            })
        except UpgradeError as error:
            self._restore_state_snapshot(prior_state)
            return Adoption(str(path), plan.rung.name, False, reason=str(error))
        self.current_model = str(path)
        self._active_version = version
        self._status = "healthy"
        self._pending = None
        self._pending_version = None
        self._pending_probe_digest = None
        outcome = Adoption(str(path), plan.rung.name, True, result.drain_s, plan.reason, {
            "engine_generates": True,
            "samples": len(reference),
            "weight_version": version,
        })
        self._last_adoption = outcome
        return outcome

    def _state_snapshot(self) -> dict[str, Any]:
        return {
            "active_version": self._active_version,
            "status": self._status,
            "pending": self._pending,
            "pending_version": self._pending_version,
            "pending_probe_digest": self._pending_probe_digest,
        }

    def _restore_state_snapshot(self, state: dict[str, Any]) -> None:
        self._active_version = state["active_version"]
        self._status = state["status"]
        self._pending = state["pending"]
        self._pending_version = state["pending_version"]
        self._pending_probe_digest = state["pending_probe_digest"]

    @staticmethod
    def _newest_time(path: Path) -> int:
        try:
            return _newest_mtime(path)
        except OSError as error:
            raise WatchError(f"checkpoint became unreadable during rollout: {path}") from error

    def run(self, *, max_polls: int | None = None) -> list[Adoption]:
        polls = 0
        while max_polls is None or polls < max_polls:
            self.poll()
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            time.sleep(self.poll_s)
        return self.adoptions

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "adopted": self.current_model,
            "server": self.base_url,
            "rollout_id": self.rollout_id,
            "status": self._status,
            "pending_checkpoint": self._pending,
            "active_version": self._active_version,
            "last_adoption": self._last_adoption.to_dict() if self._last_adoption else None,
            "rejected": self.rejected,
            "adoptions": [item.to_dict() for item in self.adoptions],
        }

    def _persist_state(self) -> None:
        payload = {
            "rollout_id": self.rollout_id,
            "current_model": self.current_model,
            "server": self.base_url,
            "served_model_name": self.server_model,
            "active_version": self._active_version,
            "pending_checkpoint": self._pending,
            "pending_version": self._pending_version,
            "pending_probe_digest": self._pending_probe_digest,
            "last_adoption": self._last_adoption.to_dict() if self._last_adoption else None,
            "rejected": self.rejected,
            "seen_mtime": self._seen_mtime,
            "settled": self._settled,
            "status": self._status,
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root, delete=False) as state_file:
            temporary = Path(state_file.name)
            state_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            state_file.flush()
            os.fsync(state_file.fileno())
        try:
            temporary.replace(self._state_path)
        finally:
            temporary.unlink(missing_ok=True)

    @contextmanager
    def _lease(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+b") as lock:
            try:
                if os.name == "nt":
                    import msvcrt

                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise WatchError(f"cannot lock {self._lock_path}; another checkpoint watcher may be active") from error
            yield

    def _load_state(self) -> None:
        try:
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as error:
            raise WatchError(f"cannot read watcher state at {self._state_path}") from error
        if not isinstance(state, dict) or not isinstance(state.get("current_model"), str):
            raise WatchError(f"invalid watcher state at {self._state_path}")
        self._status = state.get("status")
        self._pending = state.get("pending_checkpoint")
        if state.get("server") != self.base_url or state.get("served_model_name") != self.server_model:
            raise WatchError("checkpoint state belongs to a different server or model alias")
        if self._status == "degraded":
            raise WatchError(f"watcher state is degraded: {self._pending}; recover the engine before continuing")
        if self._status not in {"healthy", "applying"}:
            raise WatchError(f"watcher state is {self._status}: {self._pending}; recover the engine before continuing")
        saved_version = state.get("active_version")
        if saved_version is not None and self._status == "healthy":
            active_version = read_weight_version(self.base_url, timeout=self.timeout)
            if active_version != saved_version:
                raise WatchError("live weight version differs from watcher state; verify the active checkpoint")
        elif not saved_version and self._status == "healthy" and state["current_model"] != self.current_model:
            raise WatchError(f"current model mismatch: state has {state['current_model']}, request has {self.current_model}")
        self.current_model = state["current_model"]
        self._active_version = saved_version
        self.rejected = dict(state.get("rejected") or {})
        if not isinstance(self.rejected, dict):
            raise WatchError("invalid rejected-checkpoint state")
        last = state.get("last_adoption")
        self._last_adoption = Adoption(**last) if last else None
        self._pending_version = state.get("pending_version")
        self._pending_probe_digest = state.get("pending_probe_digest")
        try:
            self._seen_mtime.update((str(path), int(stamp)) for path, stamp in (state.get("seen_mtime") or {}).items())
            self._settled.update((str(path), int(count)) for path, count in (state.get("settled") or {}).items())
        except (AttributeError, TypeError, ValueError) as error:
            raise WatchError("invalid checkpoint settling state") from error
        for path, timestamp in self.rejected.items():
            if type(timestamp) is not int:
                raise WatchError("invalid rejected-checkpoint state")
            self._seen_mtime[path] = max(timestamp, self._seen_mtime.get(path, timestamp))
            self._settled[path] = max(self.settle_polls, self._settled.get(path, 0))
        if self._status == "applying" and (
            not self._pending
            or not self._pending_version
            or not self._pending_probe_digest
            or not Path(self.current_model).is_dir()
            or not Path(self._pending).is_dir()
        ):
            raise WatchError("interrupted upgrade has incomplete recovery metadata; inspect and recover the engine manually")

    def _recover_interrupted_swap(self) -> None:
        candidate = Path(self._pending)
        try:
            previous_version = self._active_version
            if previous_version is None:
                raise UpgradeError("interrupted rollout has no recorded previous weight version")
            reverse = plan_upgrade(
                {}, {}, current_model=str(candidate), proposed_model=self.current_model,
            )
            if reverse.rung is not Rung.WEIGHT_SWAP:
                raise UpgradeError(f"cannot safely reload the known-good checkpoint ({reverse.reason})")
            version = previous_version

            def verify_restored() -> None:
                if _probe_digest(self._capture_outputs()) != self._pending_probe_digest:
                    raise UpgradeError("known-good checkpoint does not match its pre-upgrade probe")

            result = apply_in_place(
                self.base_url, reverse, weights_path=self.current_model,
                weight_version=version, timeout=self.timeout,
                validate=self._capture_outputs, verify_rollback=verify_restored,
            )
        except UpgradeError as error:
            self._status = "degraded"
            outcome = Adoption(str(candidate), "WEIGHT_SWAP", False, reason=f"interrupted upgrade recovery failed: {error}")
            self._last_adoption = outcome
            self.adoptions = [outcome]
            self._persist_state()
            raise WatchError(outcome.reason) from error
        self._active_version = version
        self._status = "healthy"
        self._pending = None
        self._pending_version = None
        self._pending_probe_digest = None
        self.rejected[str(candidate)] = _newest_mtime(candidate)
        self._seen_mtime[str(candidate)] = self.rejected[str(candidate)]
        self._settled[str(candidate)] = self.settle_polls
        self._last_adoption = Adoption(
            str(candidate), "WEIGHT_SWAP", False, result.drain_s,
            "interrupted rollout recovered to the last verified checkpoint",
            {"recovered": True, "weight_version": version},
        )
        self.adoptions = [self._last_adoption]
        self._persist_state()

    def _capture_outputs(self) -> list[dict[str, Any]]:
        return [
            greedy_completion(
                self.base_url,
                self.server_model,
                prompt,
                max_tokens=self.validation_tokens,
                timeout=self.timeout,
            )
            for prompt in self.validation_prompts
        ]


def _probe_digest(outputs: list[dict[str, Any]]) -> str:
    serialized = json.dumps(outputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
