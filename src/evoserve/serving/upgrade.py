"""Map a serving change to an in-process reload or a new replica."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping


class Rung(enum.IntEnum):
    """The cheapest sound way to apply a change."""

    NOOP = 0
    HOT_KNOB = 1
    WEIGHT_SWAP = 2
    BLUE_GREEN = 3
    RESTART_ONLY = 4

    @property
    def needs_drain(self) -> bool:
        return self in (Rung.WEIGHT_SWAP, Rung.RESTART_ONLY)

    @property
    def needs_new_process(self) -> bool:
        return self in (Rung.BLUE_GREEN, Rung.RESTART_ONLY)


# Knobs a vLLM scheduler reads every iteration, so a rebind needs no reload.
# enable_prefix_caching is toggled via /v1/admin/reload_prefix_cache in
# vLLM >=0.35; it does not require a graph recapture or drain.
HOT_KNOBS = frozenset({"max_num_seqs", "max_num_batched_tokens", "enable_prefix_caching"})

# Knobs that only make sense with a fresh graph capture / fresh sharding.
GEOMETRY_KNOBS = frozenset(
    {
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "quantization",
        "dtype",
        "max_model_len",
        "kv_cache_dtype",
    }
)

_VERSION_SUFFIX = re.compile(r"[-_.]v?\d+$", re.IGNORECASE)


def _config_fingerprint(model: str | Path) -> str | None:
    """Fingerprint model geometry and any tokenizer metadata shipped with it."""

    path = Path(str(model)) / "config.json"
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict) or not config.get("model_type"):
        return None
    config.pop("_name_or_path", None)
    config.pop("transformers_version", None)
    checksum = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    ):
        path = Path(str(model)) / name
        if not path.is_file():
            continue
        checksum.update(name.encode("utf-8"))
        with path.open("rb") as tokenizer_file:
            for chunk in iter(lambda: tokenizer_file.read(1024 * 1024), b""):
                checksum.update(chunk)
    return checksum.hexdigest()


def model_family(model: str | Path) -> str:
    """Display a checkpoint identity, using its name when no config is available."""

    fingerprint = _config_fingerprint(model)
    if fingerprint is not None:
        return f"config:{fingerprint}"
    name = Path(model).name
    return _VERSION_SUFFIX.sub("", name).lower()


def weight_version(model: str | Path) -> str:
    """The version tag of a checkpoint directory, if it has one."""

    match = _VERSION_SUFFIX.search(Path(str(model)).name)
    return match.group(0).lstrip("-_.vV") if match else "0"


@dataclasses.dataclass(frozen=True)
class UpgradePlan:
    rung: Rung
    reason: str
    changed: Mapping[str, tuple[Any, Any]]
    reload: tuple[str, ...] = ()
    recapture_graphs: bool = False
    current_model: str = ""
    proposed_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rung": int(self.rung),
            "rung_name": self.rung.name,
            "reason": self.reason,
            "changed": {k: [v[0], v[1]] for k, v in self.changed.items()},
            "reload": list(self.reload),
            "recapture_graphs": self.recapture_graphs,
            "needs_drain": self.rung.needs_drain,
            "needs_new_process": self.rung.needs_new_process,
        }


def _diff(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    changed: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key), new.get(key)
        if before != after:
            changed[key] = (before, after)
    return changed


def plan_upgrade(
    current_knobs: Mapping[str, Any] | None,
    proposed_knobs: Mapping[str, Any] | None,
    *,
    current_model: str | None = None,
    proposed_model: str | None = None,
    remote: bool = True,
) -> UpgradePlan:
    """Pick the cheapest sound rung for a serving change.

    ``remote=True`` means the change is applied to a stock ``vllm serve``
    process over HTTP. That process reads scheduler knobs at launch and
    exposes no route to rebind them, so a knob-only change has to roll a
    replica. With ``remote=False`` (EvoServe owns the engine object in the
    same process) rung 1 is real and costs nothing.
    """

    knobs_before = dict(current_knobs or {})
    knobs_after = dict(proposed_knobs or {})
    configured_old = knobs_before.pop("model", "")
    configured_new = knobs_after.pop("model", "")
    old_model = str(current_model or configured_old)
    new_model = str(proposed_model or configured_new or old_model)
    changed = _diff(knobs_before, knobs_after)
    if old_model != new_model:
        launch_changed = bool(changed)
        changed["model"] = (old_model, new_model)
        fingerprint = _config_fingerprint(old_model) if old_model else None
        if not launch_changed and new_model and fingerprint and fingerprint == _config_fingerprint(new_model):
            return UpgradePlan(
                Rung.WEIGHT_SWAP,
                "matching checkpoint config and launch settings: reload weights in place",
                changed,
                reload=("weights",),
                current_model=old_model,
                proposed_model=new_model,
            )
        return UpgradePlan(
            Rung.BLUE_GREEN,
            "checkpoint changed with launch settings or without matching local configs",
            changed,
            reload=("model",),
            recapture_graphs=True,
        )

    if not changed:
        return UpgradePlan(Rung.NOOP, "nothing changed", changed)

    # A quantisation change rewrites parameter storage, so it needs a new
    # process; blue/green is safe when the cluster has room for both replicas.
    if "quantization" in changed or "dtype" in changed:
        return UpgradePlan(
            Rung.BLUE_GREEN,
            "quantisation changes the parameter storage layout; the loaded module tree is invalid",
            changed,
            reload=("model",),
            recapture_graphs=True,
        )

    geometry = sorted(set(changed) & GEOMETRY_KNOBS)
    if geometry:
        if "kv_cache_dtype" in geometry and set(geometry) == {"kv_cache_dtype"}:
            return UpgradePlan(
                Rung.BLUE_GREEN,
                "KV cache dtype can change decode behavior; roll a replica with the new cache",
                changed,
                reload=("kv_cache",),
                recapture_graphs=True,
            )
        return UpgradePlan(
            Rung.BLUE_GREEN,
            "parallel layout or cache shape changed; the live graphs are not valid",
            changed,
            reload=("model",),
            recapture_graphs=True,
        )

    if set(changed) <= HOT_KNOBS:
        if remote:
            return UpgradePlan(
                Rung.BLUE_GREEN,
                "a stock vllm serve reads scheduler knobs at launch and has no "
                "rebind route; roll a replica (or run the engine in-process)",
                changed,
            )
        return UpgradePlan(
            Rung.HOT_KNOB,
            "scheduler reads this every step; no drain, no reload",
            changed,
        )

    # Everything left is a launch-time flag with no in-place binding.
    return UpgradePlan(
        Rung.BLUE_GREEN,
        "launch-time flag with no in-place binding; new replica takes over",
        changed,
        reload=("scheduler",),
    )

def plan_from_files(current: str | Path, proposed: str | Path, *, remote: bool = True) -> UpgradePlan:
    """Plan from two JSON knob files, e.g. two campaign winners."""

    before = json.loads(Path(current).read_text(encoding="utf-8"))
    after = json.loads(Path(proposed).read_text(encoding="utf-8"))
    knobs_before = dict(before.get("knobs", before))
    knobs_after = dict(after.get("knobs", after))
    return plan_upgrade(
        knobs_before,
        knobs_after,
        current_model=str(before.get("model") or knobs_before.get("model") or "") or None,
        proposed_model=str(after.get("model") or knobs_after.get("model") or "") or None,
        remote=remote,
    )
