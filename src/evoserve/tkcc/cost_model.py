"""TKCC parallelism cost model (Together Compiler Sec. 4.3).

For each layer the pass time is the larger of compute and memory time plus
collective time.  Batch size is limited by HBM capacity and by the latency SLA.
Prefill and decode chip-seconds are summed and inverted into tokens/minute/chip.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any, Iterable, Mapping, Sequence


@dataclasses.dataclass(frozen=True)
class Hardware:
    name: str
    tflops: float
    hbm_gib: float
    bandwidth_gbs: float
    link_gbs: float
    link_latency_us: float = 6.0
    nodes: int = 1
    gpus_per_node: int = 8

    @property
    def gpus(self) -> int:
        return self.nodes * self.gpus_per_node


H100 = Hardware("H100", 989.5, 78.0, 3350.0, 450.0)
B200 = Hardware("B200", 2250.0, 180.0, 8000.0, 900.0)
GB300 = Hardware("GB300", 2250.0, 270.0, 8000.0, 900.0, nodes=1, gpus_per_node=4)
# Ada L20 as deployed on the test cluster: PCIe-only, 48 GiB GDDR6. 119.6 is
# the dense BF16/FP16 tensor rate (59.8 is FP32), so layout ranking does not
# flatter the card.
L20 = Hardware("L20", 119.6, 48.0, 864.0, 64.0, link_latency_us=8.0)
HARDWARE = {h.name: h for h in (H100, B200, GB300, L20)}


@dataclasses.dataclass(frozen=True)
class LayerSpec:
    kind: str
    hidden: int
    ffn: int
    experts: int = 0
    top_k: int = 0
    heads: int = 32
    kv_heads: int = 8
    sliding_window: int = 0
    global_attention: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden: int
    ffn: int
    vocab: int
    params_b: float
    active_params_b: float
    experts: int = 0
    top_k: int = 0
    heads: int = 32
    kv_heads: int = 8
    sliding_window: int = 4096
    global_layers: int = 4
    bytes_per_weight: float = 2.0
    bytes_per_kv: float = 2.0

    @property
    def params(self) -> float:
        return self.params_b * 1e9

    @property
    def active_params(self) -> float:
        return self.active_params_b * 1e9

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def active_per_layer(self) -> float:
        return self.active_params / self.layers

    def layer(self, index: int) -> LayerSpec:
        return LayerSpec(
            kind="attn+ffn",
            hidden=self.hidden,
            ffn=self.ffn,
            experts=self.experts,
            top_k=self.top_k,
            heads=self.heads,
            kv_heads=self.kv_heads,
            sliding_window=self.sliding_window,
            global_attention=index >= self.layers - self.global_layers,
        )


MODELS = {
    "llama-1b": ModelSpec("Llama-3.2-1B", 16, 2048, 8192, 128256, 1.24, 1.24, heads=32, kv_heads=8),
    "glm-5.3": ModelSpec("GLM 5.3", 92, 6144, 12288, 154880, 355.0, 32.0, experts=128, top_k=8, heads=48, kv_heads=8),
    "kimi-k3": ModelSpec("Kimi K3", 61, 7168, 14336, 163840, 1000.0, 32.0, experts=384, top_k=8, heads=56, kv_heads=8),
    "m3.1-flash": ModelSpec("MiniMax M3.1 Flash", 60, 6144, 12288, 200064, 230.0, 23.0, experts=256, top_k=8, heads=48, kv_heads=8),
    "deepseek-v4.1-flash": ModelSpec("DeepSeek v4.1 Flash", 62, 7168, 14336, 129280, 284.0, 37.0, experts=256, top_k=8, heads=64, kv_heads=8),
}


@dataclasses.dataclass(frozen=True)
class TrainingShape:
    batch: int
    isl: int
    osl: int
    mtp_accept: float = 1.0


@dataclasses.dataclass(frozen=True)
class ParallelConfig:
    tp: int = 1
    ep: int = 1
    dp: int = 1
    cp: int = 1
    replica_chips: int = 1

    @property
    def label(self) -> str:
        return f"TP{self.tp}EP{self.ep}DP{self.dp}CP{self.cp}"

    @property
    def chips(self) -> int:
        return self.tp * self.ep * self.dp * self.cp


@dataclasses.dataclass
class ConfigEstimate:
    config: ParallelConfig
    feasible: bool
    util_score: float
    tpm: float
    prefill_s: float
    decode_s: float
    ttft_s: float
    decode_tps: float
    concurrency: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"config": self.config.label}


class CostModel:
    def __init__(self, model: ModelSpec, hardware: Hardware, shape: TrainingShape, *, max_chips: int = 4096) -> None:
        self.model = model
        self.hardware = hardware
        self.shape = shape
        self.max_chips = max_chips
        self.measured_efficiency = 0.42
        self.collective_efficiency = 0.70

    # ---------------------------------------------------------------- layers
    def _attn_flops(self, layer: LayerSpec, tokens: int, seq: int) -> float:
        qkv = 2 * tokens * 3 * layer.hidden * layer.hidden
        proj = 2 * tokens * layer.hidden * layer.hidden
        score = 2 * tokens * seq * layer.hidden * 2.0
        return qkv + proj + score

    def _ffn_flops(self, layer: LayerSpec, tokens: int) -> float:
        # Active parameters per layer already include attention and routed experts.
        attn = 4 * layer.hidden * layer.hidden
        return max(0.0, 6 * tokens * self.model.active_per_layer - 4 * tokens * attn)

    def _collective_bytes(self, cfg: ParallelConfig, layer: LayerSpec, activation_bytes: float) -> float:
        bytes_moved = 0.0
        if cfg.tp > 1:
            bytes_moved += 4 * activation_bytes / cfg.tp
        if cfg.ep > 1 and layer.experts:
            bytes_moved += 2 * activation_bytes * (layer.top_k or 1) / cfg.ep
        if cfg.cp > 1:
            bytes_moved += 2 * activation_bytes
        return bytes_moved

    def _link_gbs(self, cfg: ParallelConfig) -> float:
        """Cross-node layouts pay for slower inter-node links."""
        nodes = max(1.0, math.ceil(cfg.chips / max(self.hardware.gpus_per_node, 1)))
        return self.hardware.link_gbs / nodes ** 0.5

    def _layer_time(self, cfg: ParallelConfig, tokens: int, seq: int, weights_bytes: float) -> tuple[float, float]:
        layer = self.model.layer(0)
        flops = self._attn_flops(layer, tokens, seq) + self._ffn_flops(layer, tokens)
        chips = max(cfg.tp * cfg.cp * cfg.ep, 1)
        compute = flops / (self.hardware.tflops * 1e12 * self.measured_efficiency * chips)
        activation_bytes = tokens * self.model.hidden * self.model.bytes_per_weight
        per_layer_weights = weights_bytes / max(self.model.layers, 1)
        mem_bytes = per_layer_weights / max(cfg.tp, 1) + activation_bytes * (1.0 if cfg.cp == 1 else 1.0 / cfg.cp)
        memory = mem_bytes / (self.hardware.bandwidth_gbs * 1e9 * self.collective_efficiency)
        comm_bytes = self._collective_bytes(cfg, layer, activation_bytes)
        comm = comm_bytes / (self._link_gbs(cfg) * 1e9 * self.collective_efficiency) + (self.hardware.link_latency_us * 1e-6 if comm_bytes else 0.0)
        return max(compute, memory) + comm, memory

    # ---------------------------------------------------------------- feasibility
    def weights_gib(self) -> float:
        return self.model.params * self.model.bytes_per_weight / (1 << 30)

    def kv_gib(self, cfg: ParallelConfig, tokens: int) -> float:
        per_layer = 2 * self.model.kv_heads * self.model.head_dim * tokens * self.model.bytes_per_kv
        num_layers = self.model.layers
        return num_layers * per_layer / (1 << 30) / max(cfg.tp, 1)

    def batch_memory_gib(self, cfg: ParallelConfig, batch: int, isl: int, osl: int) -> float:
        tokens = batch * (isl + osl)
        return self.kv_gib(cfg, tokens) + tokens * self.model.hidden * self.model.bytes_per_weight * 3 / (1 << 30)

    def concurrency(self, cfg: ParallelConfig, *, reserve_gib: float = 8.0) -> int:
        per_chip = self.hardware.hbm_gib - self.weights_gib() / max(cfg.tp * cfg.ep, 1) - reserve_gib
        if per_chip <= 0:
            return 0
        per_request = self.kv_gib(cfg, self.shape.isl + self.shape.osl)
        return max(0, int(per_chip / max(per_request, 1e-6)))

    def passes(self, cfg: ParallelConfig, ttft_sla: float, tps_sla: float) -> bool:
        if self.model.heads % cfg.tp:
            return False
        if cfg.ep > 1 and (not self.model.experts or self.model.experts % cfg.ep):
            return False
        if cfg.chips > self.max_chips:
            return False
        conc = min(self.concurrency(cfg), 256)
        if conc < 1:
            return False
        ttft = self.prefill_time(cfg, conc)
        tps = self.decode_tps(cfg, conc)
        return ttft <= ttft_sla and tps >= tps_sla

    # ---------------------------------------------------------------- estimates
    def prefill_time(self, cfg: ParallelConfig, concurrency: int) -> float:
        # Chunked prefill: TTFT is set by one chunk, not by the whole queue.
        chunk = min(self.shape.isl, 2048)
        batch = min(max(concurrency, 1), 32)
        tokens = batch * chunk
        per_layer, _ = self._layer_time(cfg, tokens, chunk, self.weights_gib() * (1 << 30))
        return per_layer * self.model.layers

    def decode_tps(self, cfg: ParallelConfig, concurrency: int) -> float:
        tokens = concurrency
        per_layer, _ = self._layer_time(cfg, tokens, self.shape.osl, self.weights_gib() * (1 << 30))
        step_s = per_layer * self.model.layers
        return concurrency * self.shape.mtp_accept / max(step_s, 1e-12)

    def estimate(self, cfg: ParallelConfig, *, ttft_sla: float = 1.5, tps_sla: float = 40.0) -> ConfigEstimate:
        conc = min(self.concurrency(cfg), 256)
        if conc < 1 or not self.passes(cfg, ttft_sla, tps_sla):
            return ConfigEstimate(cfg, False, 0.0, 0.0, math.inf, math.inf, math.inf, 0.0, conc, "infeasible")
        prefill = self.prefill_time(cfg, conc)
        decode = self.decode_tps(cfg, conc)
        chip_s_prefill = prefill / max(conc, 1)
        chip_s_decode = self.shape.osl / max(decode, 1e-9)
        tpm = 60.0 * (self.shape.isl + self.shape.osl) / max(chip_s_prefill + chip_s_decode, 1e-9)
        util = self._utilization(cfg)
        return ConfigEstimate(cfg, True, util, tpm, prefill, decode, prefill, decode, conc, "ok")

    def _utilization(self, cfg: ParallelConfig) -> float:
        chips = cfg.chips
        if chips > self.max_chips:
            return 0.0
        penalty = 1.0 / (1.0 + 0.08 * math.log2(max(cfg.ep, 1)) + 0.05 * math.log2(max(cfg.tp, 1)))
        return chips * penalty

    # ---------------------------------------------------------------- search
    def candidates(self) -> Iterable[ParallelConfig]:
        chips_options = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        for chips in chips_options:
            for tp in (1, 2, 4, 8, 16):
                for ep in (1, 2, 4, 8, 16, 32, 64, 128):
                    for cp in (1, 2):
                        if tp * ep * cp > chips:
                            continue
                        if chips % (tp * ep * cp):
                            continue
                        dp = chips // (tp * ep * cp)
                        yield ParallelConfig(tp, ep, dp, cp, chips)

    def rank(self, k: int = 5, *, ttft_sla: float = 1.5, tps_sla: float = 40.0) -> list[ConfigEstimate]:
        seen, estimates = set(), []
        for cfg in self.candidates():
            key = (cfg.tp, cfg.ep, cfg.dp, cfg.cp)
            if key in seen:
                continue
            seen.add(key)
            est = self.estimate(cfg, ttft_sla=ttft_sla, tps_sla=tps_sla)
            if est.feasible:
                estimates.append(est)
        estimates.sort(key=lambda e: e.tpm, reverse=True)
        return estimates[:k]

    def measured_correction(self, measured: Mapping[str, float], estimates: Mapping[str, float]) -> float:
        ratios = [measured[k] / estimates[k] for k in measured if estimates.get(k, 0) > 0]
        if not ratios:
            return 1.0
        ratios.sort()
        return ratios[len(ratios) // 2]


__all__ = [
    "B200",
    "ConfigEstimate",
    "CostModel",
    "GB300",
    "H100",
    "HARDWARE",
    "Hardware",
    "LayerSpec",
    "MODELS",
    "ModelSpec",
    "ParallelConfig",
    "TrainingShape",
]
