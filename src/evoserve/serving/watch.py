"""Continuously apply new checkpoints to a live server.

This is the part that makes the upgrade *self-evolving* rather than manual: a
training job writes checkpoint after checkpoint, and the serving process keeps
absorbing them without a restart.

Two safety rules matter more than the loop itself:

1. **A checkpoint is only adopted when it looks complete.**  A directory that
   is still being written would reload a half-written tensor set. The watcher
   requires the weight index (or a ``.ready`` marker), and requires the
   directory's newest mtime to be unchanged for one full poll.
2. **A failed reload never advances the adopted version.**  The runner resumes
   the queue either way, so a bad checkpoint costs one stall, not an outage,
   and the next poll retries instead of pretending the version is live.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from pathlib import Path
from typing import Any

from .upgrade import Rung, plan_upgrade
from .upgrade_runner import UpgradeError, apply_in_place, warmup_completion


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "rung": self.rung,
            "applied": self.applied,
            "drain_s": None if self.drain_s is None else round(self.drain_s, 3),
            "reason": self.reason,
        }


def _checkpoint_ready(path: Path) -> bool:
    if (path / ".ready").exists():
        return True
    if (path / ".incomplete").exists():
        return False
    if (path / ".ready").exists():
        return True
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return True
    # A bare shard with no index is how a writer starts: shard 1 lands before
    # the index does. Require the explicit marker instead of guessing.
    return False


def _newest_mtime(path: Path) -> float:
    newest = path.stat().st_mtime
    for child in path.iterdir():
        try:
            newest = max(newest, child.stat().st_mtime)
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
    ) -> None:
        self.root = Path(root)
        self.current_model = str(current_model)
        self.base_url = base_url
        self.server_model = server_model
        self.poll_s = poll_s
        self.settle_polls = settle_polls
        self.timeout = timeout
        self.adoptions: list[Adoption] = []
        self.rejected: set[str] = set()
        # Adopted checkpoints are never revisited. A directory listing is not
        # ordered, so "not the current model" alone would let a watcher flip
        # back and forth between two same-family checkpoints forever.
        self.applied: set[str] = set()
        self._seen_mtime: dict[str, float] = {}
        self._settled: dict[str, int] = {}

    def candidates(self) -> list[Path]:
        """Ready, stable checkpoints that are not the adopted one."""

        ready: list[Path] = []
        current_key = self._current_key()
        for path in discover_checkpoints(self.root):
            if (
                str(path) == self.current_model
                or str(path) in self.applied
                or str(path) in self.rejected
                or not _checkpoint_ready(path)
            ):
                continue
            # Monotonic adoption: a server never moves to an older checkpoint.
            # Without this, a directory listing that still contains the
            # previous step makes the watcher flip back and forth.
            if current_key is not None and _natural_key(path.name) <= current_key:
                continue
            try:
                mtime = _newest_mtime(path)
            except OSError:
                continue
            if self._seen_mtime.get(str(path)) != mtime:
                # Something changed since the last poll; restart the countdown.
                self._seen_mtime[str(path)] = mtime
                self._settled[str(path)] = 0
                self.rejected.discard(str(path))
                continue
            self._settled[str(path)] = self._settled.get(str(path), 0) + 1
            if self._settled[str(path)] >= self.settle_polls:
                ready.append(path)
        return ready

    def _current_key(self) -> tuple | None:
        current = Path(self.current_model)
        if current.parent != self.root:
            return None
        return _natural_key(current.name)

    def poll(self) -> list[Adoption]:
        """Evaluate every candidate once, in order; return what happened."""

        outcomes: list[Adoption] = []
        candidates = self.candidates()
        # Adopting every step would pay one stall per checkpoint. Only the
        # newest is worth adopting; the rest are already superseded.
        for superseded in candidates[:-1]:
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
            if plan.rung is Rung.BLUE_GREEN:
                outcomes.append(
                    Adoption(
                        path=str(path),
                        rung=plan.rung.name,
                        applied=False,
                        reason="geometry changed; this watcher only does in-place swaps",
                    )
                )
                continue
            if plan.rung is not Rung.WEIGHT_SWAP:
                continue
            try:
                result = apply_in_place(
                    self.base_url,
                    plan,
                    weights_path=str(path),
                    timeout=self.timeout,
                )
                # A reload that leaves the engine unable to generate is not an
                # upgrade. This is the cheap version of SpecPilot's token
                # forcing: prove the new weights run before adopting them.
                warmup_completion(
                    self.base_url, self.server_model, timeout=self.timeout
                )
            except UpgradeError as exc:
                # Roll back to the last known-good checkpoint. Leaving unknown
                # weights live would be worse than the stall we just paid for.
                rollback = "not attempted"
                active = self.current_model
                back = plan_upgrade(
                    {}, {}, current_model=str(path), proposed_model=active
                )
                try:
                    apply_in_place(
                        self.base_url,
                        back,
                        weights_path=active,
                        timeout=self.timeout,
                    )
                    rollback = "restored"
                except UpgradeError as rollback_error:
                    rollback = f"failed: {rollback_error}"
                outcomes.append(
                    Adoption(
                        path=str(path),
                        rung=plan.rung.name,
                        applied=False,
                        reason=f"{exc}; rollback {rollback}",
                    )
                )
                # Retrying a checkpoint that just failed verification on every
                # poll would stall the queue forever. Park it until the
                # directory changes (a rewrite clears the entry).
                self.rejected.add(str(path))
                continue
            self.current_model = str(path)
            self.applied.add(str(path))
            outcomes.append(
                Adoption(
                    path=str(path),
                    rung=plan.rung.name,
                    applied=True,
                    drain_s=result.drain_s,
                    reason=plan.reason,
                )
            )
        self.adoptions.extend(outcomes)
        return outcomes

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
            "adoptions": [item.to_dict() for item in self.adoptions],
        }
