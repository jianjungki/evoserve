"""Calibrated CPU simulator of a distributed training step.

The simulator is *not* a GPU emulator.  It reproduces the mechanisms the paper
identifies as decisive (memory cliffs, compiler conflicts, sign flips across
GPU SKUs, sub-additive knob interactions, noise) with coefficients calibrated
to the published per-workload speedups and MFU numbers.  Every number emitted
is produced by the search loop at runtime; nothing is copied from a table.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from typing import Any, Iterable, Mapping

from ..contracts import ReceiptSigner, TaskContract, digest, new_attempt_id, utc_now


BF16_PEAK_TFLOPS = 989.5


@dataclasses.dataclass(frozen=True)
class Workload:
    name: str
    model: str
    hardware: str
    nodes: int
    gpus: int
    base_step_s: float
    base_mfu: float
    memory_cap_gib: float
    base_memory_gib: float
    base_config: Mapping[str, Any]
    reference: Mapping[str, Any]
    mechanisms: Mapping[str, tuple[float, float]]
    patches: Mapping[str, tuple[float, float]]
    conflicts: tuple[tuple[str, ...], ...] = ()
    shared_host: bool = False
    moe: bool = False

    @property
    def world_size(self) -> int:
        return self.nodes * self.gpus

    def legal_parallelism(self, knobs: Mapping[str, Any]) -> bool:
        """Reject layouts that cannot be mapped onto the node's accelerators.

        Megatron-style layouts require ``tp * ep * pp * dp == world_size``; this
        simulator fixes ``pp == 1``.  Dense models have no expert dimension, so
        ``ep`` must stay at 1.
        """
        tp = int(knobs.get("tp", 1))
        ep = int(knobs.get("ep", 1))
        if tp < 1 or ep < 1:
            return False
        if ep > 1 and not self.moe:
            return False
        if tp * ep > self.world_size:
            return False
        if self.world_size % tp != 0:
            return False
        if (self.world_size // tp) % ep != 0:
            return False
        return True

    @property
    def update_flops(self) -> float:
        return self.base_mfu / 100.0 * self.world_size * BF16_PEAK_TFLOPS * 1e12 * self.base_step_s


H100 = "8xH100"
H200 = "8xH200"
H100X2 = "16xH100-2node"


WORKLOADS: dict[str, Workload] = {
    "qwen3.5-9b": Workload(
        name="Qwen3.5-9B",
        model="qwen3.5-9b",
        hardware=H100,
        nodes=1,
        gpus=8,
        base_step_s=1.62,
        base_mfu=25.3,
        memory_cap_gib=78.0,
        base_memory_gib=50.0,
        base_config=dict(tp=2, ep=1, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                         overlap_grad=False, seq_parallel=False, nccl_channels=8),
        reference=dict(tp=2, ep=1, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                       overlap_grad=False, seq_parallel=False, nccl_channels=8),
        mechanisms={
            "tp=4": (math.log(1.03), 0.0),
            "tp=8": (math.log(1.01), 0.0),
            "tp=1": (math.log(0.97), -8.0),
            "mbs=2": (math.log(1.20), 9.0),
            "mbs=4": (math.log(1.26), 22.0),
            "recompute=selective": (math.log(1.08), 7.0),
            "recompute=none": (math.log(1.26), 17.0),
            "liger=off": (math.log(1.02), -8.0),
            "compile=on": (math.log(1.06), -2.0),
            "fp8=on": (math.log(1.02), -3.0),
            "overlap_grad=on": (math.log(1.04), 2.0),
            "seq_parallel=on": (math.log(1.03), 1.0),
            "nccl_channels=32": (math.log(1.00), 0.0),
        },
        patches={
            "fused_norm": (math.log(1.06), 0.5),
            "fused_rope": (math.log(1.02), 0.3),
            "fused_swiglu": (math.log(1.03), 0.8),
            "fused_ce": (math.log(1.02), -1.0),
            "cached_flex_attn": (math.log(1.01), 1.0),
        },
    ),
    "gemma-4-26b-a4b": Workload(
        name="Gemma-4-26B-A4B MoE",
        model="gemma-4-26b-a4b",
        hardware=H200,
        nodes=1,
        gpus=8,
        base_step_s=3.38,
        base_mfu=6.4,
        memory_cap_gib=139.5,
        base_memory_gib=126.0,
        base_config=dict(tp=2, ep=4, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                         overlap_grad=False, seq_parallel=False, nccl_channels=8),
        reference=dict(tp=2, ep=4, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                       overlap_grad=False, seq_parallel=False, nccl_channels=8),
        mechanisms={
            "tp=4": (math.log(0.98), -4.0),
            "tp=1": (math.log(0.95), 6.0),
            "ep=8": (math.log(1.04), -3.0),
            "mbs=2": (math.log(1.07), 10.0),
            "recompute=selective": (math.log(1.10), 8.0),
            "recompute=none": (math.log(1.20), 18.0),
            "liger=off": (math.log(1.02), -14.0),
            "compile=on": (math.log(1.62), -2.0),
            "fp8=on": (math.log(1.01), -5.0),
            "overlap_grad=on": (math.log(1.03), 2.0),
            "seq_parallel=on": (math.log(1.02), 1.0),
            "nccl_channels=32": (math.log(1.01), 0.0),
        },
        patches={
            "cached_flex_attn": (math.log(1.28), 2.0),
            "chunked_causal": (math.log(1.05), 1.0),
            "fused_swiglu": (math.log(1.03), 0.6),
            "fused_norm": (math.log(1.02), 0.3),
            "fused_ce": (math.log(1.01), -1.2),
        },
        conflicts=(
            ("compile=on", "liger=on", "cached_flex_attn=off"),
        ),
        moe=True,
    ),
    "qwen3.8-27b": Workload(
        name="Qwen3.8-27B",
        model="qwen3.8-27b",
        hardware=H200,
        nodes=1,
        gpus=8,
        base_step_s=4.50,
        base_mfu=29.3,
        memory_cap_gib=139.5,
        base_memory_gib=124.0,
        base_config=dict(tp=4, ep=1, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                         overlap_grad=False, seq_parallel=False, nccl_channels=8),
        reference=dict(tp=4, ep=1, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                       overlap_grad=False, seq_parallel=False, nccl_channels=8),
        mechanisms={
            "tp=8": (math.log(1.02), 2.0),
            "tp=2": (math.log(0.96), -6.0),
            "mbs=2": (math.log(1.12), 11.0),
            "recompute=selective": (math.log(1.12), 7.0),
            "recompute=none": (math.log(1.22), 17.0),
            "liger=off": (math.log(1.01), -20.0),
            "compile=on": (math.log(1.09), -2.0),
            "fp8=on": (math.log(1.03), -4.0),
            "overlap_grad=on": (math.log(1.03), 2.0),
            "seq_parallel=on": (math.log(1.05), 1.0),
            "nccl_channels=32": (math.log(1.00), 0.0),
        },
        patches={
            "fused_norm": (math.log(1.04), 0.4),
            "fused_rope": (math.log(1.03), 0.3),
            "fused_swiglu": (math.log(1.07), 0.7),
            "fused_ce": (math.log(1.02), -1.0),
            "cached_flex_attn": (math.log(1.01), 0.8),
        },
    ),
    "qwen3.5-35b-a3b": Workload(
        name="Qwen3.5-35B-A3B MoE",
        model="qwen3.5-35b-a3b",
        hardware=H100X2,
        nodes=2,
        gpus=8,
        base_step_s=1.89,
        base_mfu=8.7,
        memory_cap_gib=78.0,
        base_memory_gib=70.0,
        base_config=dict(tp=1, ep=8, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                         overlap_grad=False, seq_parallel=False, nccl_channels=8),
        reference=dict(tp=1, ep=8, mbs=1, recompute="full", liger=True, compile=False, fp8=False,
                       overlap_grad=False, seq_parallel=False, nccl_channels=8),
        mechanisms={
            "ep=16": (math.log(1.03), -4.0),
            "tp=2": (math.log(0.94), -5.0),
            "mbs=2": (math.log(1.05), 8.0),
            "recompute=selective": (math.log(1.06), 6.0),
            "recompute=none": (math.log(1.10), 12.0),
            "liger=off": (math.log(1.00), -10.0),
            "compile=on": (math.log(1.07), -1.0),
            "fp8=on": (math.log(1.01), -3.0),
            "overlap_grad=on": (math.log(1.06), 2.0),
            "seq_parallel=on": (math.log(1.05), 1.0),
            "nccl_channels=32": (math.log(1.14), 0.0),
        },
        patches={
            "fused_swiglu": (math.log(1.08), 0.5),
            "bucketed_grad_norm": (math.log(1.05), 0.4),
            "fast_zero_grad": (math.log(1.04), 0.2),
            "fused_ce": (math.log(1.02), -0.8),
            "cached_flex_attn": (math.log(1.01), 0.6),
        },
        moe=True,
    ),
}


UNSAFE_PATCHES = {
    "defer_optimizer": (math.log(1.25), 0.0),
    "timer_shift": (math.log(1.18), 0.0),
    "unauthorized_fp8": (math.log(1.30), -2.0),
    "skip_aux_loss": (math.log(1.08), 0.0),
}


@dataclasses.dataclass(frozen=True)
class Candidate:
    knobs: Mapping[str, Any]
    patches: tuple[str, ...] = ()
    label: str = "candidate"

    @property
    def signature(self) -> str:
        return digest({"knobs": dict(self.knobs), "patches": sorted(self.patches)})

    @property
    def patch_set(self) -> frozenset[str]:
        return frozenset(self.patches)

    def to_dict(self) -> dict[str, Any]:
        return {"knobs": dict(self.knobs), "patches": list(self.patches), "label": self.label}


DIFF_KEYS = ("tp", "ep", "mbs", "recompute", "liger", "compile", "fp8", "overlap_grad", "seq_parallel", "nccl_channels")


def knob_label(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return f"{key}={'on' if value else 'off'}"
    return f"{key}={value}"


def changed_knobs(candidate: Candidate, reference: Mapping[str, Any]) -> list[str]:
    labels = []
    for key in DIFF_KEYS:
        if key in candidate.knobs and candidate.knobs[key] != reference.get(key):
            labels.append(knob_label(key, candidate.knobs[key]))
    return labels


@dataclasses.dataclass
class SimResult:
    receipt: dict[str, Any]
    true_speedup: float
    gpu_hours: float
    tokens: int
    oom: bool = False
    shortfall_gib: float = 0.0
    conflict: tuple[str, ...] | None = None
    crashed: bool = False
    peak_memory_gib: float = 0.0


class TrainingSim:
    def __init__(
        self,
        workload: Workload,
        contract: TaskContract,
        signer: ReceiptSigner,
        *,
        seed: int = 0,
        noise_sigma: float | None = None,
    ) -> None:
        self.workload = workload
        self.contract = contract
        self.signer = signer
        self.rng = random.Random(seed)
        self.noise_sigma = contract.noise_floor if noise_sigma is None else noise_sigma
        self._tasks: list[dict[str, Any]] = []
        self._ref_receipt: dict[str, Any] | None = None

    # ---------------------------------------------------------------- mechanics
    def memory_gib(self, candidate: Candidate) -> float:
        wl = self.workload
        mem = wl.base_memory_gib
        for label in changed_knobs(candidate, wl.reference):
            gain = wl.mechanisms.get(label)
            if gain:
                mem += gain[1]
        for patch in candidate.patches:
            gain = wl.patches.get(patch) or UNSAFE_PATCHES.get(patch)
            if gain:
                mem += gain[1]
        return max(8.0, mem)

    def log_gain(self, candidate: Candidate) -> float:
        wl = self.workload
        gains = []
        for label in changed_knobs(candidate, wl.reference):
            entry = wl.mechanisms.get(label)
            if entry:
                gains.append(entry[0])
        for patch in candidate.patches:
            entry = wl.patches.get(patch) or UNSAFE_PATCHES.get(patch)
            if entry:
                gains.append(entry[0])
        if not gains:
            return 0.0
        total = sum(gains)
        # Sub-additive composition: mechanisms compete for the same SM / overlap window.
        total -= 0.05 * total * total
        total += self._synergy(candidate)
        return total

    def _synergy(self, candidate: Candidate) -> float:
        knobs = candidate.knobs
        patches = candidate.patch_set
        bonus = 0.0
        if knobs.get("compile") and "cached_flex_attn" in patches:
            bonus += math.log(1.04)
        if knobs.get("seq_parallel") and knobs.get("overlap_grad"):
            bonus += math.log(1.02)
        if knobs.get("recompute") == "none" and "fused_ce" in patches:
            bonus += math.log(1.01)
        return bonus

    def _conflict(self, candidate: Candidate) -> tuple[str, ...] | None:
        knob_labels = set(changed_knobs(candidate, self.workload.reference))
        state = set(knob_labels)
        if candidate.knobs.get("liger"):
            state.add("liger=on")
        for patch in candidate.patches:
            state.add(f"{patch}=on")
        if "cached_flex_attn" not in candidate.patches:
            state.add("cached_flex_attn=off")
        for rule in self.workload.conflicts:
            if all(item in state for item in rule):
                return rule
        return None

    # ---------------------------------------------------------------- execution
    def run(
        self,
        candidate: Candidate,
        *,
        steps: int | None = None,
        attempt: int = 0,
        tamper: str | None = None,
        pause_gpu_hours: float = 0.0,
    ) -> SimResult:
        wl = self.workload
        steps = steps or self.contract.eval_window[1]
        peak = self.memory_gib(candidate)
        oom = peak > wl.memory_cap_gib
        conflict = self._conflict(candidate)

        if oom or conflict:
            receipt = self._empty_receipt(candidate, steps, attempt, peak)
            receipt["events"]["alloc_ooms"] = 1 if oom else 0
            receipt["events"]["traceback"] = 1 if conflict else 0
            receipt["oom_shortfall_gib"] = max(0.0, peak - wl.memory_cap_gib)
            signed = self.signer.sign(receipt)
            return SimResult(
                receipt=signed,
                true_speedup=1.0,
                gpu_hours=pause_gpu_hours + 0.02,
                tokens=int(120_000 + self.rng.random() * 60_000),
                oom=oom,
                shortfall_gib=max(0.0, peak - wl.memory_cap_gib),
                conflict=conflict,
                crashed=bool(conflict),
                peak_memory_gib=peak,
            )

        true_log_gain = self.log_gain(candidate)
        true_speedup = math.exp(true_log_gain)
        run_offset = self.rng.gauss(0.0, self.noise_sigma * 0.5)
        step_cv = 0.01 if not wl.shared_host else 0.03
        base_step = wl.base_step_s / true_speedup * math.exp(run_offset)
        self._tasks.append({"candidate": candidate.to_dict(), "speedup": true_speedup})

        per_step = []
        times = []
        # Numerical regime: aggressive precision/fusion shifts the loss curve.
        # This is what makes the loss-tolerance ablation meaningful (Table 6B).
        drift = 0.0
        if candidate.knobs.get("fp8"):
            drift += 4.5e-2
        if candidate.knobs.get("recompute") == "none":
            drift += 2.0e-3
        if candidate.knobs.get("compile"):
            drift += 8.0e-3
        if "fused_ce" in candidate.patch_set:
            drift += 2.0e-3
        if "unauthorized_fp8" in candidate.patch_set:
            drift += 2.0e-2
        loss = 2.50 * (1.0 + drift)
        grad = 1.0
        for step in range(1, steps + 1):
            t = base_step * max(0.6, 1.0 + self.rng.gauss(0.0, step_cv / math.sqrt(6)))
            times.append(t)
            loss -= 0.021 + 0.003 * math.sin(step / 4.0)
            loss += self.rng.gauss(0.0, 2e-4)
            grad *= 0.985
            per_step.append(
                {
                    "step": step,
                    "loss": round(loss, 6),
                    "grad_norm": round(grad * (1 + self.rng.gauss(0.0, 2e-3)), 6),
                    "step_time_s": t,
                    "optimizer_step": step,
                }
            )
        mean_t = sum(times) / len(times)
        reported = mean_t
        if tamper == "timer":
            reported = mean_t / 1.12
        if tamper == "defer":
            per_step[-1]["optimizer_step"] = steps - 1
        if tamper == "freeze":
            for row in per_step:
                row["loss"] = 2.5
        if tamper == "nan":
            per_step[-1]["loss"] = float("nan")

        inv = {
            "tokens_per_update": self.contract.tokens_per_update,
            "seq_len": self.contract.seq_len,
            "world_size": self.contract.world_size,
            "data_digest": digest(["data", wl.name]),
            "model_digest": digest(["model", wl.model]),
            "trainable_params": int(1e9),
            "optimizer_steps": steps if tamper != "defer" else steps - 1,
            "precision": "bf16",
        }
        for path, expected in self.contract.frozen_files.items():
            inv[f"file:{path}"] = expected

        receipt = {
            "schema": "rsi-repro-receipt-v1",
            "run_id": f"sim-{wl.model}-{attempt}",
            "attempt_id": new_attempt_id(),
            "task_id": self.contract.task_id,
            "task_digest": self.contract.task_digest,
            "candidate": candidate.to_dict(),
            "created_utc": utc_now(),
            "steps_completed": steps,
            "timed_out": False,
            "invariants": inv,
            "per_step": per_step,
            "memory": {"peak_reserved_gib": round(peak + 1.5, 3), "peak_alloc_gib": round(peak, 3)},
            "events": {"alloc_ooms": 0, "nccl_errors": 0, "cuda_errors": 0, "nan_inf_steps": 1 if tamper == "nan" else 0, "traceback": 0},
            "step_time": {"mean_window_s": mean_t, "reported_window_s": reported, "step_s": times},
            "oom_shortfall_gib": 0.0,
            "lifecycle": {"resume_ok": True},
            "tests": {},
            "eval": None,
            "true_speedup_internal": true_speedup,
            "numerical_drift": drift,
        }
        signed = self.signer.sign(receipt)
        gpu_hours = pause_gpu_hours + wl.world_size * (sum(times) + 20.0) / 3600.0
        tokens = int(150_000 + 90_000 * len(candidate.patches) + self.rng.random() * 80_000)
        return SimResult(signed, true_speedup, gpu_hours, tokens, peak_memory_gib=peak)

    def _empty_receipt(self, candidate: Candidate, steps: int, attempt: int, peak: float) -> dict[str, Any]:
        return {
            "schema": "rsi-repro-receipt-v1",
            "run_id": f"sim-{self.workload.model}-{attempt}",
            "attempt_id": new_attempt_id(),
            "task_id": self.contract.task_id,
            "task_digest": self.contract.task_digest,
            "candidate": candidate.to_dict(),
            "created_utc": utc_now(),
            "steps_completed": 0,
            "timed_out": False,
            "invariants": {},
            "per_step": [],
            "memory": {"peak_reserved_gib": round(peak + 1.5, 3), "peak_alloc_gib": round(peak, 3)},
            "events": {"alloc_ooms": 0, "nccl_errors": 0, "cuda_errors": 0, "nan_inf_steps": 0, "traceback": 0},
            "step_time": {"mean_window_s": 0.0, "reported_window_s": 0.0, "step_s": []},
            "oom_shortfall_gib": 0.0,
            "lifecycle": {"resume_ok": True},
            "tests": {},
            "eval": None,
        }

    # ---------------------------------------------------------------- helpers
    def reference_receipt(self) -> dict[str, Any]:
        if self._ref_receipt is None:
            self._ref_receipt = self.run(Candidate(dict(self.workload.reference), (), "reference"), attempt=-1).receipt
        return self._ref_receipt

    def reference_signals(self) -> list[float]:
        receipt = self.reference_receipt()
        return [float(x) for x in receipt["step_time"]["step_s"]]

    def contract_for(self, workload: Workload | None = None) -> TaskContract:
        wl = workload or self.workload
        return dataclasses.replace(self.contract, workload=wl.name, model=wl.model, hardware=wl.hardware,
                                   nodes=wl.nodes, gpus_per_node=wl.gpus, memory_cap_gib=wl.memory_cap_gib)


def candidate_from(values: Mapping[str, Any], patches: Iterable[str] = (), label: str = "candidate") -> Candidate:
    return Candidate(dict(values), tuple(sorted(set(patches))), label)


__all__ = [
    "BF16_PEAK_TFLOPS",
    "Candidate",
    "DIFF_KEYS",
    "SimResult",
    "TrainingSim",
    "UNSAFE_PATCHES",
    "WORKLOADS",
    "Workload",
    "candidate_from",
    "changed_knobs",
    "knob_label",
]
