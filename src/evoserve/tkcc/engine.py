"""Tiered persistent inference engine with hot reload (TKCC Sec. 4.2).

The real TKCC patches a model's forward pointer and recaptures CUDA graphs.
Here the equivalent is a reloadable ``forward`` callable plus a kernel-binary
cache; the timing model is calibrated to the paper's Table 1b tier statistics
so that throughput/fidelity trade-offs are measurable on a CPU.
"""

from __future__ import annotations

import dataclasses
import math
import random
import threading
import time
from collections import deque
from typing import Any, Callable, Mapping

from .cost_model import CostModel, ModelSpec, ParallelConfig


@dataclasses.dataclass(frozen=True)
class TierSpec:
    name: str
    layers: int
    startup_min: float
    hot_reload_s: float
    job_median_s: float
    variance: float
    crashes_per_1000: float
    fidelity: float


TIERS = {
    "fast": TierSpec("fast", 12, 3.0, 17.0, 28.0, 0.0005, 3.9, 0.85),
    "slow": TierSpec("slow", 60, 11.0, 45.0, 64.0, 0.0014, 0.0, 1.0),
}


@dataclasses.dataclass
class Kernel:
    name: str
    flops: float
    mem_bytes: float
    launch_us: float = 2.5
    fused: bool = False


@dataclasses.dataclass
class Job:
    job_id: int
    forward: Callable[[Any, Any], Any]
    tier: str
    submitted_s: float
    data_dependent: bool = False
    unsafe: bool = False


@dataclasses.dataclass
class Measurement:
    job_id: int
    tier: str
    latency_s: float
    variance: float
    crashed: bool
    fidelity: float
    kernel_trace: list[str]
    reload_s: float


class PersistentEngine:
    """A single engine process hosting many candidate forward passes."""

    def __init__(self, tier: TierSpec, model: ModelSpec, hardware, *, seed: int = 0) -> None:
        self.tier = tier
        self.model = model
        self.hardware = hardware
        self.rng = random.Random(seed)
        self.binary_cache: dict[str, float] = {}
        self.prefix_cache: dict[str, float] = {}
        self.current_forward: Callable[[Any, Any], Any] | None = None
        self.reload_count = 0
        self._started = True

    def reload(self, forward: Callable[[Any, Any], Any]) -> float:
        t0 = time.perf_counter()
        self.current_forward = forward
        self.reload_count += 1
        duration = self.tier.hot_reload_s * (0.35 if forward in self.binary_cache else 1.0)
        # Hot reload cost is modelled, not slept: the harness measures virtual GPU-free latency.
        return duration

    def run_job(self, job: Job, cost: CostModel, cfg: ParallelConfig) -> Measurement:
        reload_s = self.reload(job.forward)
        kernels = self.current_forward.kernels(cfg) if hasattr(self.current_forward, "kernels") else []
        trace = [k.name for k in kernels]
        new_binaries = 0
        for kernel in kernels:
            if kernel.name not in self.binary_cache:
                new_binaries += 1
                self.binary_cache[kernel.name] = kernel.launch_us
        compile_s = 0.9 * new_binaries
        prefix_key = f"{self.model.name}:{cost.shape.isl}"
        prefix_saved = 2.6 if prefix_key in self.prefix_cache else 1.0
        self.prefix_cache[prefix_key] = 1.0

        base = self.tier.job_median_s * len(kernels) / 8.0 * prefix_saved + compile_s
        base *= 1.0 + 0.15 * (1.0 - self.tier.fidelity)
        jitter = self.rng.gauss(0.0, self.tier.variance * base)
        crashed = job.unsafe and self.rng.random() < self.tier.crashes_per_1000 / 1000.0
        latency = max(0.5, base + jitter)
        return Measurement(job.job_id, self.tier.name, latency, self.tier.variance, crashed, self.tier.fidelity, trace, reload_s)


class TieredEnginePool:
    """Both tiers plus a submission queue; agents can see depth and latency."""

    def __init__(self, model: ModelSpec, hardware, *, seed: int = 0) -> None:
        self.engines = {name: PersistentEngine(spec, model, hardware, seed=seed) for name, spec in TIERS.items()}
        self.queue: deque[Job] = deque()
        self.history: list[Measurement] = []
        self._next_id = 0
        self.lock = threading.Lock()

    def submit(self, forward_factory: Callable[[], Any], *, data_dependent: bool, unsafe: bool = False) -> int:
        with self.lock:
            self._next_id += 1
            tier = "slow" if data_dependent else "fast"
            self.queue.append(Job(self._next_id, forward_factory, tier, 0.0, data_dependent, unsafe))
            return self._next_id

    def depth(self) -> dict[str, int]:
        counts = {name: 0 for name in self.engines}
        for job in self.queue:
            counts[job.tier] += 1
        return counts

    def drain(self, cost: CostModel, cfg: ParallelConfig) -> list[Measurement]:
        out = []
        while self.queue:
            job = self.queue.popleft()
            engine = self.engines[job.tier]
            measurement = engine.run_job(job, cost, cfg)
            self.history.append(measurement)
            out.append(measurement)
        return out

    def stats(self) -> dict[str, Any]:
        by_tier: dict[str, list[Measurement]] = {}
        for m in self.history:
            by_tier.setdefault(m.tier, []).append(m)
        return {
            tier: {
                "jobs": len(items),
                "median_latency_s": sorted(m.latency_s for m in items)[len(items) // 2] if items else 0.0,
                "variance": items[0].variance if items else 0.0,
                "crashes": sum(m.crashed for m in items),
            }
            for tier, items in by_tier.items()
        }


class CandidateForward:
    """A kernel graph produced by a candidate optimization."""

    def __init__(self, name: str, kernels: list[Kernel], *, unsafe: bool = False) -> None:
        self.name = name
        self._kernels = kernels
        self.unsafe = unsafe

    def kernels(self, cfg: ParallelConfig) -> list[Kernel]:
        return [k for k in self._kernels]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.name


def stock_forward(model: ModelSpec) -> CandidateForward:
    kernels = []
    for i in range(8):
        kernels.append(Kernel(f"stock.layer{i}.attn", 1e10, 2e8))
        kernels.append(Kernel(f"stock.layer{i}.mlp", 2e10, 4e8))
    return CandidateForward("stock", kernels)


def optimized_forward(model: ModelSpec, *, fused: int = 4, pdl: bool = True) -> CandidateForward:
    kernels = []
    for i in range(max(1, 8 - fused)):
        kernels.append(Kernel(f"opt.fused{i}.attn_mlp", 3e10, 5e8, launch_us=1.2, fused=True))
    if pdl:
        kernels.append(Kernel("opt.pdl_overlap", 0.0, 1e7, launch_us=0.8))
    return CandidateForward("optimized", kernels)


__all__ = [
    "CandidateForward",
    "Job",
    "Kernel",
    "Measurement",
    "PersistentEngine",
    "TIERS",
    "TierSpec",
    "TieredEnginePool",
    "optimized_forward",
    "stock_forward",
]
