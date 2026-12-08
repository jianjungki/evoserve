"""Model metadata and TKCC-to-vLLM layout adapters.

TKCC's cost model needs layer geometry, not just a Hugging Face model ID.
This module accepts explicit metadata from a JSON file (or the small built-in
paper table), builds ``ModelSpec`` objects, and legalizes a TKCC layout into
vLLM's parallel flags.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping

from ..tkcc.cost_model import MODELS, Hardware, ModelSpec, ParallelConfig, CostModel, TrainingShape


# Qwen3.5-9B is a hybrid-attention VLM: only every fourth layer keeps a KV
# cache, so a full-attention cost estimate would badly overstate its HBM need.
# The TKCC starts below are therefore capped to small, verified TP/DP shapes
# rather than pretending the generic cost model is exact for this family.
BUILTIN_SERVING_SPECS: dict[str, ModelSpec] = {
    "qwen3.5-9b": ModelSpec(
        name="Qwen3.5-9B",
        layers=32,
        hidden=4096,
        ffn=12288,
        vocab=248320,
        params_b=9.0,
        active_params_b=9.0,
        experts=0,
        top_k=0,
        heads=16,
        kv_heads=4,
        sliding_window=4096,
        global_layers=8,
        bytes_per_weight=2.0,
        bytes_per_kv=2.0,
    ),
    # Qwen3.8-27B ships as an FP8 (e4m3, 128x128 block) VLM that vLLM loads
    # through its ``Qwen3_5ForConditionalGeneration`` family (the same hybrid
    # hybrid GDN/full-attention family as the 9B: 64 layers, three
    # linear_attention layers per one full_attention layer (48 GDN + 16 full),
    # 24 heads / 4 KV heads / head_dim 256.  Only the 16 full-attention layers
    # keep a KV cache, and FP8 weights are one byte each, so the generic
    # "layers x KV" estimate has to be replaced by a full-attention count.
    "qwen3.8-27b": ModelSpec(
        name="Qwen3.8-27B-FP8",
        layers=64,
        hidden=5120,
        ffn=17408,
        vocab=248320,
        params_b=27.0,
        active_params_b=27.0,
        experts=0,
        top_k=0,
        heads=24,
        kv_heads=4,
        sliding_window=4096,
        global_layers=16,
        bytes_per_weight=1.0,
        bytes_per_kv=2.0,
    ),
}

# Layouts that have been checked against Qwen3.5's 16 attention heads and the
# 1/4 full-attention layer count. They are seeds, not claims: every one is
# still measured on the real server.
SAFE_STARTS: dict[str, tuple[ParallelConfig, ...]] = {
    "qwen3.5-9b": (
        ParallelConfig(tp=1, ep=1, dp=1),
        ParallelConfig(tp=2, ep=1, dp=1),
        ParallelConfig(tp=1, ep=1, dp=2),
    ),
    # 24 attention heads are divisible by TP=1/2/4/8; 27 GiB of FP8 weights
    # leave little room for KV on one 46 GiB L20, so TP2 is a legal fallback
    # rather than the default.  Every start is still measured on the real card.
    "qwen3.8-27b": (
        ParallelConfig(tp=1, ep=1, dp=1),
        ParallelConfig(tp=2, ep=1, dp=1),
        ParallelConfig(tp=4, ep=1, dp=1),
    ),
}


class ModelSpecError(ValueError):
    """Model metadata is missing or inconsistent with the requested layout."""


FIELDS = (
    "name",
    "layers",
    "hidden",
    "ffn",
    "vocab",
    "params_b",
    "active_params_b",
    "experts",
    "top_k",
    "heads",
    "kv_heads",
    "sliding_window",
    "global_layers",
    "bytes_per_weight",
    "bytes_per_kv",
)


def model_spec_from_mapping(payload: Mapping[str, Any]) -> ModelSpec:
    missing = [key for key in FIELDS if key not in payload]
    if missing:
        raise ModelSpecError(f"model spec missing fields: {missing}")
    try:
        spec = ModelSpec(
            name=str(payload["name"]),
            layers=int(payload["layers"]),
            hidden=int(payload["hidden"]),
            ffn=int(payload["ffn"]),
            vocab=int(payload["vocab"]),
            params_b=float(payload["params_b"]),
            active_params_b=float(payload["active_params_b"]),
            experts=int(payload.get("experts", 0)),
            top_k=int(payload.get("top_k", 0)),
            heads=int(payload["heads"]),
            kv_heads=int(payload["kv_heads"]),
            sliding_window=int(payload.get("sliding_window", 4096)),
            global_layers=int(payload.get("global_layers", 4)),
            bytes_per_weight=float(payload.get("bytes_per_weight", 2.0)),
            bytes_per_kv=float(payload.get("bytes_per_kv", 2.0)),
        )
    except (TypeError, ValueError) as exc:
        raise ModelSpecError(f"invalid model spec: {exc}") from exc
    validate_model_spec(spec)
    return spec


def validate_model_spec(spec: ModelSpec) -> None:
    if spec.layers <= 0 or spec.hidden <= 0 or spec.ffn <= 0:
        raise ModelSpecError("layers, hidden, and ffn must be positive")
    if spec.heads <= 0 or spec.hidden % spec.heads:
        raise ModelSpecError("hidden must be divisible by heads")
    if spec.kv_heads <= 0 or spec.heads % spec.kv_heads:
        raise ModelSpecError("heads must be divisible by kv_heads")
    if spec.experts == 1:
        raise ModelSpecError("experts=1 is ambiguous; use 0 for dense or >=2 for MoE")
    if spec.experts and not 0 < spec.top_k <= spec.experts:
        raise ModelSpecError("MoE models need 0 < top_k <= experts")
    if spec.params_b <= 0 or spec.active_params_b <= 0:
        raise ModelSpecError("parameter counts must be positive")
    if spec.active_params_b > spec.params_b:
        raise ModelSpecError("active_params_b cannot exceed params_b")


def load_model_spec(path: str | Path) -> ModelSpec:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelSpecError(f"cannot read model spec {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ModelSpecError("model spec must be a JSON object")
    return model_spec_from_mapping(payload)


def builtin_model_spec(key: str) -> ModelSpec:
    spec = BUILTIN_SERVING_SPECS.get(key) or MODELS.get(key)
    if spec is None:
        raise ModelSpecError(
            f"unknown built-in model spec {key!r}; choose from "
            f"{sorted(set(MODELS) | set(BUILTIN_SERVING_SPECS))}"
        )
    return spec


def safe_starts(key: str) -> tuple[ParallelConfig, ...]:
    """Verified-by-hand seed layouts for hybrid-attention or off-table models."""

    exact = SAFE_STARTS.get(key)
    if exact:
        return exact
    # ``safe_starts`` is called with the spec name, which may carry a precision
    # suffix ("qwen3.8-27b-fp8") that the short key does not.
    for name, starts in SAFE_STARTS.items():
        if key.startswith(name):
            return starts
    return ()


def layout_to_knobs(layout: ParallelConfig, spec: ModelSpec) -> dict[str, Any]:
    """Map a legal TKCC layout to vLLM serving knobs.

    vLLM's expert-parallel group spans TP x DP.  TKCC counts TP, EP, and DP as
    independent chip dimensions, so ``TKCC EP`` is represented by multiplying
    vLLM's DP size and enabling expert parallel.  A dense model cannot enable
    it.  ``cp`` has no direct analogue in the supported vLLM CLI surface, so a
    non-unit CP is rejected rather than silently dropped.
    """

    if layout.cp != 1:
        raise ModelSpecError("context parallel has no supported vLLM serving mapping")
    if layout.ep > 1 and not spec.experts:
        raise ModelSpecError(f"{spec.name} is dense; expert parallel is illegal")
    if spec.heads % layout.tp:
        raise ModelSpecError(f"{spec.heads} heads are not divisible by TP={layout.tp}")
    vllm_dp = layout.dp * layout.ep
    if spec.experts and spec.experts % vllm_dp:
        raise ModelSpecError(
            f"{spec.experts} experts are not divisible by the vLLM EP group "
            f"TP*layout DP={layout.tp * vllm_dp}"
        )
    knobs: dict[str, Any] = {"tensor_parallel_size": layout.tp}
    if vllm_dp > 1:
        knobs["data_parallel_size"] = vllm_dp
    if layout.ep > 1:
        knobs["enable_expert_parallel"] = True
    return knobs


def worlds(layout: ParallelConfig) -> int:
    return layout.tp * layout.dp * max(layout.ep, 1)


def tkcc_starts(
    spec: ModelSpec,
    *,
    gpus: int,
    hardware: Hardware,
    input_len: int,
    output_len: int,
    top_k: int = 3,
    max_context: int = 32768,
) -> list[dict[str, Any]]:
    """Top legal TKCC layouts mapped to vLLM knobs, for multi-start search."""

    verified = safe_starts(spec.name.lower())
    if verified:
        knobs_list = []
        for layout in verified:
            if worlds(layout) > gpus:
                continue
            knobs = layout_to_knobs(layout, spec)
            knobs["max_model_len"] = min(max_context, max(input_len + output_len, 2048))
            knobs_list.append({
                "layout": layout.label,
                "world_size": worlds(layout),
                "tpm": 0.0,
                "knobs": knobs,
            })
        return knobs_list[:top_k]

    shape = TrainingShape(batch=1, isl=input_len, osl=output_len)
    model = CostModel(spec, hardware, shape, max_chips=max(gpus, 1))
    ranked = model.rank(max(top_k * 4, 8), ttft_sla=2.0, tps_sla=1.0)
    starts: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for estimate in ranked:
        layout = estimate.config
        if worlds(layout) > gpus:
            continue
        try:
            knobs = layout_to_knobs(layout, spec)
        except ModelSpecError:
            continue
        key = (layout.tp, layout.dp, layout.ep)
        if key in seen:
            continue
        seen.add(key)
        knobs["max_model_len"] = min(max_context, max(input_len + output_len, 2048))
        starts.append(
            {
                "layout": layout.label,
                "world_size": worlds(layout),
                "tpm": estimate.tpm,
                "knobs": knobs,
            }
        )
        if len(starts) >= top_k:
            break
    return starts


__all__ = [
    "BUILTIN_SERVING_SPECS",
    "SAFE_STARTS",
    "ModelSpecError",
    "builtin_model_spec",
    "layout_to_knobs",
    "load_model_spec",
    "model_spec_from_mapping",
    "safe_starts",
    "tkcc_starts",
    "validate_model_spec",
    "worlds",
]
