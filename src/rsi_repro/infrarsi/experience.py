"""Structured cross-hardware experience bank (InfraRSI Sec. 5)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOFLINES = {
    "H20": {"tflops": 148.0, "bandwidth_gbs": 4000.0, "link_gbs": 450.0, "nodes": 1},
    "H100": {"tflops": 989.5, "bandwidth_gbs": 3350.0, "link_gbs": 450.0, "nodes": 1},
    "H200": {"tflops": 989.5, "bandwidth_gbs": 4800.0, "link_gbs": 450.0, "nodes": 1},
    "GB300": {"tflops": 2250.0, "bandwidth_gbs": 8000.0, "link_gbs": 900.0, "nodes": 1},
}


def sku_of(hardware: str) -> str:
    for name in ("GB300", "H200", "H100", "H20"):
        if name in hardware:
            return name
    return hardware


@dataclasses.dataclass(frozen=True)
class Environment:
    gpu_sku: str
    node_count: int
    gpus_per_node: int
    interconnect: str
    framework: str
    model_family: str
    param_bucket: str
    seq_bucket: str
    parallel_layout: str
    software: str = ""

    @property
    def roofline(self) -> dict[str, float]:
        return ROOFLINES.get(self.gpu_sku, {"tflops": 989.5, "bandwidth_gbs": 3350.0, "link_gbs": 450.0, "nodes": 1})

    def distance(self, other: "Environment") -> float:
        d = 0.0
        d += 1.0 if self.gpu_sku != other.gpu_sku else 0.0
        d += 1.0 if self.node_count != other.node_count else 0.0
        c = {
            "param_bucket": self._bucket_size(self.param_bucket),
            "seq_bucket": self._bucket_size(self.seq_bucket),
        }
        o = {
            "param_bucket": self._bucket_size(other.param_bucket),
            "seq_bucket": self._bucket_size(other.seq_bucket),
        }
        for key in c:
            if c[key] > 0 and o[key] > 0:
                d += abs(math.log(c[key] / o[key]))
        if self.parallel_layout != other.parallel_layout:
            d += 0.25
        return d

    @staticmethod
    def _bucket_size(bucket: str) -> float:
        digits = "".join(ch for ch in bucket if ch.isdigit())
        return float(digits) if digits else 0.0


@dataclasses.dataclass
class Observation:
    environment: Environment
    knobs: Mapping[str, Any]
    patches: tuple[str, ...]
    step_s: float
    peak_memory_gib: float
    oom_shortfall_gib: float = 0.0
    verified: bool = False
    verdicts: tuple[str, ...] = ()


@dataclasses.dataclass
class Effect:
    mechanism: str
    log_speedup: float
    coverage: str
    environment: Environment
    evidence_tier: int = 1
    noise_floor: float = 0.0004


class ExperienceBank:
    def __init__(self) -> None:
        self.observations: list[Observation] = []
        self.effects: list[Effect] = []

    def add_observation(self, observation: Observation) -> None:
        self.observations.append(observation)

    def add_effective(self, mechanism: str, log_speedup: float, environment: Environment, *, coverage: str = "covered") -> None:
        self.effects.append(Effect(mechanism, log_speedup, coverage, environment))

    def retrieve(self, target: Environment, *, exclude_same_task: bool = True, min_coverage: str = "partial") -> list[Effect]:
        rank = {"covered": 0, "partial": 1, "null": 2, "unobserved": 3}
        eligible = []
        for effect in self.effects:
            if effect.environment.framework != target.framework:
                continue
            if rank[effect.coverage] > rank[min_coverage]:
                continue
            if exclude_same_task and effect.environment.model_family == target.model_family and effect.environment.gpu_sku == target.gpu_sku:
                continue
            eligible.append((effect.coverage, effect.environment.distance(target), effect))
        eligible.sort(key=lambda item: (rank[item[0]], item[1]))
        return [item[2] for item in eligible]

    def best_knobs(self, target: Environment) -> tuple[Mapping[str, Any], tuple[str, ...]] | None:
        candidates = [o for o in self.observations if o.verified and o.environment.gpu_sku != target.gpu_sku]
        if not candidates:
            return None
        best = min(candidates, key=lambda o: o.step_s * math.exp(o.environment.distance(target)))
        return best.knobs, best.patches

    def priors(self, target: Environment) -> dict[str, float]:
        priors: dict[str, float] = {}
        for effect in self.retrieve(target):
            key = effect.mechanism
            if key not in priors or abs(effect.log_speedup) > abs(priors[key]):
                priors[key] = effect.log_speedup
        return priors

    def save(self, path: str | os.PathLike[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "observations": [
                {
                    "environment": dataclasses.asdict(o.environment),
                    "knobs": dict(o.knobs),
                    "patches": list(o.patches),
                    "step_s": o.step_s,
                    "peak_memory_gib": o.peak_memory_gib,
                    "oom_shortfall_gib": o.oom_shortfall_gib,
                    "verified": o.verified,
                }
                for o in self.observations
            ],
            "effects": [
                {
                    "mechanism": e.mechanism,
                    "log_speedup": e.log_speedup,
                    "coverage": e.coverage,
                    "environment": dataclasses.asdict(e.environment),
                }
                for e in self.effects
            ],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ExperienceBank":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls()
        for item in raw.get("observations", []):
            bank.observations.append(Observation(
                Environment(**item["environment"]), item["knobs"], tuple(item["patches"]),
                float(item["step_s"]), float(item["peak_memory_gib"]), float(item.get("oom_shortfall_gib", 0.0)),
                bool(item.get("verified", False)),
            ))
        for item in raw.get("effects", []):
            bank.effects.append(Effect(item["mechanism"], float(item["log_speedup"]), item["coverage"], Environment(**item["environment"])))
        return bank


def seed_bank_from_table() -> ExperienceBank:
    """The eleven seed packs' sign-flip structure, encoded as environment records."""
    bank = ExperienceBank()
    h20 = Environment("H20", 1, 8, "nvlink", "megatron", "qwen3", "8", "8k", "tp2")
    h100 = Environment("H100", 1, 8, "nvlink", "megatron", "qwen3", "8", "8k", "tp2")
    h200 = Environment("H200", 1, 8, "nvlink", "megatron", "qwen3", "8", "8k", "tp2")
    h200_27 = Environment("H200", 1, 8, "nvlink", "megatron", "qwen3", "27", "8k", "tp4")
    h100x2 = Environment("H100", 2, 8, "ib400", "megatron", "qwen3", "35", "8k", "ep8")
    bank.add_effective("fp8=on", math.log(1.58), h20)
    bank.add_effective("fp8=on", math.log(1.30), h200)
    bank.add_effective("tp=2", math.log(1.24), h20)
    bank.add_effective("tp=2", math.log(0.96), h100)
    bank.add_effective("te_fp8_attn=on", math.log(1.06), h20)
    bank.add_effective("te_fp8_attn=on", math.log(0.92), h200)
    bank.add_effective("compile=on", math.log(1.24), h20)
    bank.add_effective("compile=on", math.log(1.07), h200)
    bank.add_effective("alltoall+grouped_gemm", math.log(1.92), h20)
    bank.add_effective("alltoall+grouped_gemm", math.log(1.95), h200)
    bank.add_effective("nccl_channels=32", math.log(1.102), h100x2)
    bank.add_effective("liger=off", -math.log(1.08), h100)
    bank.add_effective("recompute=none", math.log(1.12), h100)
    bank.add_effective("compile=on", math.log(1.09), h200_27)
    return bank


__all__ = ["Effect", "Environment", "ExperienceBank", "Observation", "ROOFLINES", "seed_bank_from_table", "sku_of"]
