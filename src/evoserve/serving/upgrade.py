"""Plan the smallest safe way to apply a serving change without a full restart.

The engine and the forward pass are separated the same way RSInfer separates
its microkernel from Logic Units:

* **State layer** — weights, the tokenizer, CUDA graphs. Expensive to rebuild
  and the reason a restart costs minutes. It survives every upgrade here.
* **Logic layer** — scheduler knobs, speculative config, request handling.
  Cheap to rebind; a vLLM process can repoint some of this in place.

Given a change set, `plan_upgrade` picks the cheapest rung that is still sound.
The rungs mirror RSInfer's Action Ladder, collapsed to what a stock ``vllm
serve`` process can actually do:

| rung | change | traffic | mechanism |
| :--- | :--- | :--- | :--- |
| 0 | nothing changed | none | no-op |
| 1 | runtime knob (batch size, seqs) | none | no drain, next step reads it |
| 2 | weights only, same geometry | drain short window | pause(keep) + reload + resume |
| 3 | geometry / new model | overlap | blue/green: warm new replica, cut over |
| 4 | unsupported (quant change, TP resize) | full | reject, a restart is required |

Anything that changes the model's parallel layout or quantization cannot be
absorbed by an existing process. Pretending otherwise is how a "hot reload"
silently serves corrupted output, so those land on rung 4 and are refused.
"""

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
HOT_KNOBS = frozenset({"max_num_seqs", "max_num_batched_tokens"})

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

# Fields that decide whether two checkpoints can share one loaded module tree
# and one set of captured CUDA graphs. Path names are not evidence; these are.
_GEOMETRY_FIELDS = (
    "architectures",
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "torch_dtype",
    "tie_word_embeddings",
)


def _config_fingerprint(model: str | Path) -> str | None:
    """Hash the geometry of a local checkpoint, or return None."""

    path = Path(str(model)) / "config.json"
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    picked: dict[str, Any] = {key: config.get(key) for key in _GEOMETRY_FIELDS}
    quant = config.get("quantization_config") or {}
    picked["quant"] = quant.get("quant_method") or config.get("quantization")
    text = json.dumps(picked, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def model_family(model: str | Path) -> str:
    """A coarse identity for a checkpoint path or repo id.

    For a local directory the answer comes from ``config.json``: two copies of
    the same architecture with the same layer count and quantisation are one
    family even when the folders are named differently. That is the property
    that decides whether an in-place ``reload_weights`` is safe.

    A repo id has no config on disk, so it falls back to the name with a
    trailing version tag removed: ``...-fp8-v2`` and ``...-fp8-v3`` match.
    """

    fingerprint = _config_fingerprint(model)
    if fingerprint is not None:
        return f"config:{fingerprint}"
    name = Path(str(model)).name if str(model).startswith("/") else str(model).rsplit("/", 1)[-1]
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
    changed = _diff(knobs_before, knobs_after)

    old_model = current_model or str(knobs_before.get("model", ""))
    new_model = proposed_model or str(knobs_after.get("model", old_model))

    if not changed and old_model == new_model:
        return UpgradePlan(Rung.NOOP, "nothing changed", changed)

    # A quantisation change rewrites every parameter's storage layout, so the
    # live module tree and its CUDA graphs cannot be reused at all.
    if "quantization" in changed or "dtype" in changed:
        return UpgradePlan(
            Rung.RESTART_ONLY,
            "quantisation changes the parameter storage layout; the loaded module tree is invalid",
            changed,
            reload=("model",),
            recapture_graphs=True,
        )

    geometry = sorted(set(changed) & GEOMETRY_KNOBS)
    if geometry:
        return UpgradePlan(
            Rung.BLUE_GREEN,
            "parallel layout or cache shape changed; the live graphs are not valid",
            changed,
            reload=("model",),
            recapture_graphs=True,
        )

    # Same architecture, different checkpoint: reload_weights keeps the
    # tokenizer, the CUDA graphs and the HTTP server alive.
    if old_model and new_model and model_family(old_model) == model_family(new_model):
        return UpgradePlan(
            Rung.WEIGHT_SWAP,
            "same architecture, new weights: drain, reload in place, resume",
            changed,
            reload=("weights",),
        )

    if old_model and new_model:
        return UpgradePlan(
            Rung.BLUE_GREEN,
            f"checkpoint family {model_family(old_model)!r} -> {model_family(new_model)!r} "
            "changes weight shapes; serve it as a new replica",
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

    def read(path: str | Path) -> dict[str, Any]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return dict(payload.get("knobs", payload))

    return plan_upgrade(read(current), read(proposed), remote=remote)
