"""EvoServe RISE loop: propose, measure, verify, learn, retest.

The three source systems contribute different pieces:

* InferRSI: external agent proposals, frozen baseline, signed evidence, and an
  independent final retest.
* InfraRSI: Cholesky Bayesian time surrogate, experience transfer, multi-start
  initialization, and noise-gated promotion.
* TKCC: parallelism/TPM cost model, used to seed legal serving layouts.

This module is deliberately a *serving* controller.  It does not claim TKCC's
hot reload: vLLM generally requires a new process for a new launch
configuration.  Repeats of one candidate reuse one server process; a different
candidate and the final retest each get a fresh process.
"""

from __future__ import annotations

import dataclasses
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import ReceiptSigner, digest, utc_now
from ..infrarsi.experience import Environment, ExperienceBank, Observation
from ..infrarsi.models import CholeskyTimeModel
from ..tkcc.cost_model import HARDWARE, ModelSpec
from .model_spec import ModelSpecError, tkcc_starts
from .proposals import AgentProposal
from .verify import ServingVerifier, campaign_decision
from .vllm import DisplayNameServer, ServingError, VLLMBackend, candidate_args, is_omni_model, verify_speculative_equivalence


PARALLEL_KEYS = (
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "enable_expert_parallel",
)


class EvolutionCampaignError(ValueError):
    """The campaign configuration cannot produce trustworthy evidence."""


@dataclasses.dataclass(frozen=True)
class CandidateSeed:
    candidate_id: str
    knobs: Mapping[str, Any]
    origin: str
    hypothesis: str = ""
    layout: str = ""
    tpm: float = 0.0
    features: tuple[str, ...] = ()

    @property
    def priority(self) -> int:
        return {"agent": 0, "tkcc": 1, "exploration": 2}.get(self.origin, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.candidate_id,
            "knobs": dict(self.knobs),
            "origin": self.origin,
            "hypothesis": self.hypothesis,
            "layout": self.layout,
            "tpm": self.tpm,
            "features": list(self.features),
        }


@dataclasses.dataclass(frozen=True)
class EvolutionConfig:
    model: str
    baseline: Mapping[str, Any]
    proposals: Sequence[AgentProposal] = ()
    model_spec: ModelSpec | None = None
    gpus: int = 8
    hardware: str = "H100"
    num_prompts: int = 128
    input_len: int = 1024
    output_len: int = 128
    repeats: int = 2
    final_repeats: int = 2
    max_failure_rate: float = 0.0
    min_relative_gain: float = 0.02
    max_ttft_regression: float = 0.20
    max_tpot_ms: float | None = None
    max_candidates: int = 8
    explores: int = 1
    min_observed_repeats: int = 2
    launcher: Sequence[str] = ("vllm",)
    out: Path = Path("results/evolve")
    experience: Path | None = None
    model_description: str = ""
    token_equivalence: bool = True


def _is_mock(launcher: Sequence[str]) -> bool:
    return tuple(launcher) == ("mock",) or "fake_server" in " ".join(launcher)


def _parallel_layout(knobs: Mapping[str, Any]) -> str:
    return (
        f"TP{knobs.get('tensor_parallel_size', 1)}"
        f"DP{knobs.get('data_parallel_size', 1)}"
        f"EP{'on' if knobs.get('enable_expert_parallel') else '1'}"
    )


def _model_environment(spec: ModelSpec | None, config: EvolutionConfig, knobs: Mapping[str, Any]) -> Environment:
    family = (spec.name if spec else config.model).split("/")[-1].split("-")[0].lower()
    params = spec.params_b if spec else 0.0
    return Environment(
        gpu_sku=config.hardware,
        node_count=max(1, math.ceil((_world_from_knobs(knobs)) / 8)),
        gpus_per_node=8,
        interconnect="nvlink",
        framework="vllm",
        model_family=family,
        param_bucket=f"{params:g}" if params else "unknown",
        seq_bucket=f"{config.input_len + config.output_len}",
        parallel_layout=_parallel_layout(knobs),
        software="vllm",
    )


def _world_from_knobs(knobs: Mapping[str, Any]) -> int:
    return (
        int(knobs.get("tensor_parallel_size", 1))
        * int(knobs.get("pipeline_parallel_size", 1))
        * int(knobs.get("data_parallel_size", 1))
    )


def merge_knobs(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Inherit baseline launch settings, replacing an explicitly new layout."""

    merged = dict(base)
    if any(key in overlay for key in PARALLEL_KEYS):
        for key in PARALLEL_KEYS:
            merged.pop(key, None)
    merged.update(overlay)
    return merged


def features_for(knobs: Mapping[str, Any], baseline: Mapping[str, Any]) -> tuple[str, ...]:
    """Indicator features for every setting that differs from the frozen baseline."""

    features: list[str] = []
    for key in sorted(knobs):
        value = knobs[key]
        if _same_as_baseline(key, value, baseline):
            continue
        if isinstance(value, bool):
            features.append(f"{key}={'on' if value else 'off'}")
            continue
        features.append(f"{key}={json.dumps(value, sort_keys=True, ensure_ascii=False)}")
    return tuple(features)


def _same_as_baseline(key: str, value: Any, baseline: Mapping[str, Any]) -> bool:
    if key in baseline:
        return baseline[key] == value
    # vLLM launch defaults.  An explicit default is not a real change.
    defaults = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": False,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "enforce_eager": False,
        "trust_remote_code": False,
    }
    return key in defaults and defaults[key] == value


def validate_candidate_layout(config: EvolutionConfig, knobs: Mapping[str, Any], *, candidate_id: str) -> None:
    world = (
        int(knobs.get("tensor_parallel_size", 1))
        * int(knobs.get("pipeline_parallel_size", 1))
        * int(knobs.get("data_parallel_size", 1))
    )
    if world > config.gpus:
        raise EvolutionCampaignError(f"candidate {candidate_id} needs {world} GPUs, but --gpus is {config.gpus}")
    if config.model_spec is not None:
        tp = int(knobs.get("tensor_parallel_size", 1))
        if config.model_spec.heads % tp:
            raise EvolutionCampaignError(
                f"candidate {candidate_id}: TP={tp} does not divide "
                f"{config.model_spec.heads} attention heads"
            )
        if knobs.get("enable_expert_parallel") and not config.model_spec.experts:
            raise EvolutionCampaignError(f"candidate {candidate_id} enables expert parallel for a dense model")
        # vLLM's expert-parallel group spans TP x DP, not DP alone.
        ep_group = tp * int(knobs.get("data_parallel_size", 1)) if knobs.get("enable_expert_parallel") else 1
        if config.model_spec.experts and ep_group > 1 and config.model_spec.experts % ep_group:
            raise EvolutionCampaignError(
                f"candidate {candidate_id}: vLLM EP group TP*DP={ep_group} does not divide "
                f"{config.model_spec.experts} experts"
            )


def _dedupe(seeds: Sequence[CandidateSeed], *, baseline: Mapping[str, Any] | None = None) -> list[CandidateSeed]:
    """Drop repeated candidates, and any candidate identical to the baseline.

    A TKCC start can legalise to exactly the frozen baseline (TP1 on one GPU).
    Spending a multi-minute server launch to re-measure the baseline under a
    different name yields no information and displaces a real arm.
    """

    out: list[CandidateSeed] = []
    seen: set[str] = set()
    frozen = digest(dict(baseline)) if baseline is not None else None
    for seed in seeds:
        key = digest(seed.knobs)
        if key in seen or (frozen is not None and key == frozen):
            continue
        seen.add(key)
        out.append(seed)
    return out


def _exploration_knobs(baseline: Mapping[str, Any], existing: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Cheap, legal knob edits that are not already covered by another start."""

    options: list[dict[str, Any]] = []
    # vLLM 0.35 turns prefix caching and chunked prefill on by default, so an
    # explicit ``True`` is a no-op.  Only propose the flag when the frozen
    # baseline disabled it; otherwise the "exploration" arm re-measures the
    # baseline under a different name and dilutes the budget.
    if baseline.get("enable_prefix_caching") is False:
        options.append({"enable_prefix_caching": True})
    if baseline.get("enable_chunked_prefill") is False:
        options.append({"enable_chunked_prefill": True})
    # A single doubled batch cannot find the bandwidth-bound optimum (the
    # Qwen3.8-27B sweep plateaued only at seqs=64). Explore a geometric
    # ladder instead; the launch-failure path prunes whatever does not fit.
    _SEQS_LADDER = (2, 4, 8, 16, 32, 64)
    current_seqs = int(baseline.get("max_num_seqs") or 0)
    for seqs in _SEQS_LADDER:
        if seqs > current_seqs:
            options.append({"max_num_seqs": seqs, "enforce_eager": False})
    current_gmu = float(baseline.get("gpu_memory_utilization") or 0.0)
    for gmu in (0.90, 0.95):
        if gmu > current_gmu:
            options.append({"gpu_memory_utilization": gmu})
    covered = {digest(merge_knobs(baseline, knobs)) for knobs in existing}
    return [option for option in options if digest(merge_knobs(baseline, option)) not in covered]


def build_candidates(config: EvolutionConfig) -> list[CandidateSeed]:
    """Multi-start set: TKCC layouts, external proposals, and exploration."""

    baseline_knobs = dict(config.baseline.get("knobs") or {})
    seeds: list[CandidateSeed] = []
    if config.model_spec is not None:
        hardware = HARDWARE.get(config.hardware)
        if hardware is None:
            raise EvolutionCampaignError(f"unknown hardware {config.hardware!r}; choose from {sorted(HARDWARE)}")
        try:
            starts = tkcc_starts(
                config.model_spec,
                gpus=config.gpus,
                hardware=hardware,
                input_len=config.input_len,
                output_len=config.output_len,
                top_k=3,
            )
        except ModelSpecError as exc:
            raise EvolutionCampaignError(str(exc)) from exc
        if not starts:
            weights = config.model_spec.params_b * config.model_spec.bytes_per_weight
            raise EvolutionCampaignError(
                f"TKCC found no legal layout for {config.model_spec.name} on "
                f"{config.gpus}x {config.hardware}: {weights:.0f} GiB of weights "
                f"(before KV cache) does not fit the requested chip budget; "
                "raise --gpus, choose a larger-memory SKU, or omit the model spec "
                "to run agent/exploration candidates only"
            )
        baseline_parallel = {key: baseline_knobs.get(key, 1 if key != "enable_expert_parallel" else False) for key in PARALLEL_KEYS}
        skipped = 0
        for index, start in enumerate(starts):
            knobs = merge_knobs(baseline_knobs, start["knobs"])
            if all(knobs.get(key, 1 if key != "enable_expert_parallel" else False) == baseline_parallel[key] for key in PARALLEL_KEYS):
                # TKCC is a *parallelism* search: a start that legalises to the
                # baseline layout measures nothing new about parallelism, and
                # each measurement costs a full server launch.
                skipped += 1
                continue
            seeds.append(
                CandidateSeed(
                    candidate_id=f"tkcc-{index + 1 - skipped}-{start['layout']}",
                    knobs=knobs,
                    origin="tkcc",
                    hypothesis="TKCC TPM ranking start; measure whether the estimate transfers to vLLM",
                    layout=start["layout"],
                    tpm=float(start["tpm"]),
                    features=features_for(knobs, baseline_knobs),
                )
            )
    for proposal in config.proposals:
        knobs = merge_knobs(baseline_knobs, proposal.knobs)
        seeds.append(
            CandidateSeed(
                candidate_id=proposal.proposal_id,
                knobs=knobs,
                origin="agent",
                hypothesis=proposal.hypothesis,
                features=features_for(knobs, baseline_knobs),
            )
        )
    exploration = _exploration_knobs(baseline_knobs, [seed.knobs for seed in seeds])
    for index, overlay in enumerate(exploration[: max(0, config.explores)]):
        knobs = merge_knobs(baseline_knobs, overlay)
        name = next(iter(overlay))
        seeds.append(
            CandidateSeed(
                candidate_id=f"explore-{index + 1}-{name}",
                knobs=knobs,
                origin="exploration",
                hypothesis="One legal exploration knob not present in the frozen baseline",
                features=features_for(knobs, baseline_knobs),
            )
        )
    seeds = _dedupe(seeds, baseline=baseline_knobs)
    for seed in seeds:
        try:
            candidate_args(seed.knobs)
        except ValueError as exc:
            raise EvolutionCampaignError(f"candidate {seed.candidate_id}: {exc}") from exc
        validate_candidate_layout(config, seed.knobs, candidate_id=seed.candidate_id)
    seeds.sort(key=lambda seed: (seed.priority, -seed.tpm, seed.candidate_id))
    return seeds[: config.max_candidates]


def _verifier(
    config: EvolutionConfig,
    knobs: Mapping[str, Any],
    *,
    signer: ReceiptSigner,
    real: bool,
    baseline: Mapping[str, Any] | None = None,
) -> ServingVerifier:
    return ServingVerifier(
        model=config.model,
        expected_knobs=knobs,
        input_len=config.input_len,
        output_len=config.output_len,
        num_prompts=config.num_prompts,
        max_failure_rate=config.max_failure_rate,
        max_ttft_regression=config.max_ttft_regression,
        require_real_backend=real,
        signer=signer,
        baseline=baseline,
    )


def _decision(receipts: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any], config: EvolutionConfig) -> dict[str, Any]:
    return campaign_decision(
        receipts,
        baseline=baseline,
        min_relative_gain=config.min_relative_gain,
        max_ttft_regression=config.max_ttft_regression,
        max_tpot_ms=config.max_tpot_ms,
    )


def _receipt_median_tpot(receipts: Sequence[Mapping[str, Any]]) -> float:
    values = [float((receipt.get("benchmark") or {}).get("mean_tpot_ms", 0.0)) for receipt in receipts]
    return statistics.median(values) if values else 0.0


def _backend(config: EvolutionConfig, signer: ReceiptSigner, *, log_dir: Path) -> VLLMBackend:
    if _is_mock(config.launcher):
        return DisplayNameServer(model=config.model, log_dir=log_dir, signer=signer)
    return VLLMBackend(
        model=config.model,
        launcher=tuple(config.launcher),
        log_dir=log_dir,
        signer=signer,
    )


def run_evolution_campaign(config: EvolutionConfig, *, signer: ReceiptSigner | None = None) -> dict[str, Any]:
    """Run a complete proposal -> measure -> learn -> retest campaign."""

    if config.repeats < 2 or config.final_repeats < 2:
        raise EvolutionCampaignError("repeats and final_repeats must both be >= 2")
    if signer is None:
        raise EvolutionCampaignError("a persistent signer is required")
    if is_omni_model(config.model):
        raise EvolutionCampaignError(
            "the text RSI campaign refuses omni-modality models; "
            "use vLLM-Omni with a modality-specific quality gate"
        )
    real = not _is_mock(config.launcher)
    config.out.mkdir(parents=True, exist_ok=True)
    baseline = dict(config.baseline)
    baseline_knobs = dict(baseline.get("knobs") or {})
    base_check = _verifier(config, baseline_knobs, signer=signer, real=real).verify(baseline)
    if not base_check.accepted:
        raise EvolutionCampaignError(f"baseline receipt rejected: {base_check.reason}")

    candidates = build_candidates(config)
    if not candidates:
        raise EvolutionCampaignError("no legal candidates; provide proposals, a model spec, or exploration knobs")

    bank = ExperienceBank.load(config.experience) if config.experience and config.experience.exists() else ExperienceBank()
    baseline_tpot = float((baseline.get("benchmark") or {}).get("mean_tpot_ms", 0.0))
    vocabulary = sorted({feature for seed in candidates for feature in seed.features})
    time_model = CholeskyTimeModel(vocabulary) if vocabulary else CholeskyTimeModel([])
    backend = _backend(config, signer, log_dir=config.out / "logs")
    measured: list[dict[str, Any]] = []
    pending = list(candidates)
    round_index = 0

    while pending and round_index < config.max_candidates:
        if measured:
            # InfraRSI-style acquisition: prefer high upper-confidence gain, then
            # the deterministic origin/TKCC order that broke ties at start-up.
            pending.sort(
                key=lambda seed: (
                    -time_model.upper(list(seed.features), k=1.0),
                    seed.priority,
                    -seed.tpm,
                    seed.candidate_id,
                )
            )
        seed = pending.pop(0)
        round_index += 1
        try:
            receipts = backend.run_repeated(
                seed.knobs,
                repeats=config.repeats,
                num_prompts=config.num_prompts,
                input_len=config.input_len,
                output_len=config.output_len,
            )
        except ServingError as exc:
            # A launch that cannot come up (OOM, unsupported flag for this build)
            # is a measured outcome, not a crash: record it and keep searching.
            measured.append(
                {
                    "candidate": seed.to_dict(),
                    "verified": False,
                    "verifications": [],
                    "receipts": [],
                    "decision": {"promote": False, "reason": f"launch failed: {exc}"},
                    "model_updated": False,
                    "error": str(exc),
                }
            )
            continue
        verifications = [
            _verifier(config, seed.knobs, signer=signer, real=real, baseline=baseline).verify(receipt.receipt)
            for receipt in receipts
        ]
        token_check = (
            verify_speculative_equivalence(backend, seed.knobs, enabled=config.token_equivalence)
            if real
            else {"required": False, "passed": True, "reason": "mock backend"}
        )
        decision = _decision([receipt.receipt for receipt in receipts], baseline, config)
        if not token_check["passed"]:
            decision.update(promote=False, reason="speculative token equivalence did not pass")
        verified = all(verification.accepted for verification in verifications) and token_check["passed"]
        median_tpot = _receipt_median_tpot([receipt.receipt for receipt in receipts])
        learned = False
        enough_evidence = len(receipts) >= config.min_observed_repeats
        if real and verified and enough_evidence and baseline_tpot > 0 and median_tpot > 0:
            log_speedup = math.log(baseline_tpot / median_tpot)
            time_model.add(list(seed.features), log_speedup)
            bank.add_observation(
                Observation(
                    environment=_model_environment(config.model_spec, config, seed.knobs),
                    knobs=dict(seed.knobs),
                    patches=(),
                    step_s=median_tpot / 1000.0,
                    peak_memory_gib=0.0,
                    verified=True,
                )
            )
            for feature in seed.features:
                bank.add_effective(
                    feature,
                    log_speedup,
                    _model_environment(config.model_spec, config, seed.knobs),
                )
            learned = True
        measured.append(
            {
                "candidate": seed.to_dict(),
                "verified": verified,
                "verifications": [verification.to_dict() for verification in verifications],
                "token_equivalence": token_check,
                "receipts": [receipt.receipt for receipt in receipts],
                "decision": decision,
                "model_updated": learned,
            }
        )

    eligible = [
        row
        for row in measured
        if row["verified"] and row["decision"]["promote"] and real
    ]
    selected = max(eligible, key=lambda row: row["decision"]["relative_gain"]) if eligible else None
    final_retest: dict[str, Any] | None = None
    promoted = False
    promotion_reason = "no verified candidate cleared the noise gate"
    if selected is not None:
        winner_knobs = selected["candidate"]["knobs"]
        # A separate call starts a new process.  This is the InferRSI independent
        # final retest, not a replay of the search receipts.
        final_receipts = backend.run_repeated(
            winner_knobs,
            repeats=config.final_repeats,
            num_prompts=config.num_prompts,
            input_len=config.input_len,
            output_len=config.output_len,
        )
        final_verifications = [
            _verifier(config, winner_knobs, signer=signer, real=real, baseline=baseline).verify(receipt.receipt)
            for receipt in final_receipts
        ]
        final_decision = _decision([receipt.receipt for receipt in final_receipts], baseline, config)
        final_verified = all(verification.accepted for verification in final_verifications)
        final_token_check = verify_speculative_equivalence(backend, winner_knobs, enabled=config.token_equivalence)
        final_verified = final_verified and final_token_check["passed"]
        if not final_token_check["passed"]:
            final_decision.update(promote=False, reason="speculative token equivalence did not pass")
        promoted = bool(final_verified and final_decision["promote"] and real)
        promotion_reason = (
            "final retest reproduced the verified gain"
            if promoted
            else f"final retest failed: {final_decision['reason']}" if not final_decision["promote"]
            else "final retest failed receipt verification"
        )
        final_retest = {
            "candidate_id": selected["candidate"]["id"],
            "knobs": dict(winner_knobs),
            "verified": final_verified,
            "token_equivalence": final_token_check,
            "verifications": [verification.to_dict() for verification in final_verifications],
            "receipts": [receipt.receipt for receipt in final_receipts],
            "decision": final_decision,
            "fresh_process": True,
        }

    if config.experience is not None:
        bank.save(config.experience)
    payload = {
        "schema": "evoserve-evolve-campaign-v1",
        "at": utc_now(),
        "papers": {
            "tkcc": "arXiv:2611.14681",
            "infrarsi": "arXiv:2611.11558",
            "inferrsi": "https://github.com/InferMatrixLab/InferRSI",
        },
        "model": config.model,
        "model_description": config.model_description,
        "backend": "mock" if not real else "vllm",
        "promotion_authorized": real,
        "baseline": baseline,
        "baseline_verification": base_check.to_dict(),
        "config": {
            "gpus": config.gpus,
            "hardware": config.hardware,
            "num_prompts": config.num_prompts,
            "input_len": config.input_len,
            "output_len": config.output_len,
            "repeats": config.repeats,
            "final_repeats": config.final_repeats,
            "max_candidates": config.max_candidates,
            "min_relative_gain": config.min_relative_gain,
            "max_ttft_regression": config.max_ttft_regression,
            "token_equivalence": config.token_equivalence,
            "persistent_session": True,
            "parallel_layouts": [seed.layout for seed in candidates if seed.layout],
        },
        "candidates": measured,
        "time_model": time_model.summary(),
        "experience": {
            "observations": len(bank.observations),
            "effects": len(bank.effects),
            "persisted": str(config.experience) if config.experience else None,
        },
        "selected": None if selected is None else selected["candidate"],
        "final_retest": final_retest,
        "promoted": promoted,
        "promotion_reason": promotion_reason,
        "winner": None if not promoted else selected["candidate"],
    }
    out_path = config.out / "evolve_campaign.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    payload["out"] = str(out_path)
    return payload


def config_from_cli(
    *,
    model: str,
    baseline_path: str | Path,
    proposals: Sequence[AgentProposal] = (),
    model_spec: ModelSpec | None = None,
    gpus: int = 8,
    hardware: str = "H100",
    num_prompts: int = 128,
    input_len: int = 1024,
    output_len: int = 128,
    repeats: int = 2,
    final_repeats: int = 2,
    max_failure_rate: float = 0.0,
    min_relative_gain: float = 0.02,
    max_ttft_regression: float = 0.20,
    max_candidates: int = 8,
    max_tpot_ms: float | None = None,
    explores: int = 1,
    launcher: str = "vllm",
    out: str | Path = "results/evolve",
    experience: str | Path | None = None,
    token_equivalence: bool = True,
) -> EvolutionConfig:
    from .vllm import launch_prefix

    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    return EvolutionConfig(
        model=model,
        baseline=baseline,
        proposals=proposals,
        model_spec=model_spec,
        gpus=gpus,
        hardware=hardware,
        num_prompts=num_prompts,
        input_len=input_len,
        output_len=output_len,
        repeats=repeats,
        final_repeats=final_repeats,
        max_failure_rate=max_failure_rate,
        min_relative_gain=min_relative_gain,
        max_ttft_regression=max_ttft_regression,
        max_candidates=max_candidates,
        max_tpot_ms=max_tpot_ms,
        explores=explores,
        launcher=launch_prefix(launcher),
        out=Path(out),
        experience=Path(experience) if experience else None,
        token_equivalence=token_equivalence,
    )


__all__ = [
    "CandidateSeed",
    "EvolutionCampaignError",
    "EvolutionConfig",
    "build_candidates",
    "config_from_cli",
    "features_for",
    "merge_knobs",
    "run_evolution_campaign",
]
