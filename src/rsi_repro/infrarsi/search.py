"""Budgeted compositional search: InfraRSI Sec. 4.

The controller is deliberately *not* an LLM loop.  It implements the
deterministic mechanisms the paper credits for the gains, and exposes a single
proposal hook so that an LLM can be plugged in as an additional prior:

    1. multi-start full-configuration initialization,
    2. global Cholesky time / right-censored Tobit memory models,
    3. empirical-Bayes prior calibration with contrarian big-knob probes,
    4. failure blame attribution and bundle completion,
    5. high-impact trust-region escape, tabu dedup and code-patch stacking.
"""

from __future__ import annotations

import dataclasses
import math
import random
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..contracts import TaskContract
from ..verifier import Verifier
from .experience import Environment, ExperienceBank, Observation
from .models import CholeskyTimeModel, TobitMemoryLedger, build_vocabulary
from .sim import Candidate, TrainingSim, Workload, candidate_from, changed_knobs, knob_label


KNOB_SPACE: dict[str, Sequence[Any]] = {
    "tp": (1, 2, 4, 8),
    "ep": (1, 2, 4, 8, 16),
    "mbs": (1, 2, 4),
    "recompute": ("full", "selective", "none"),
    "liger": (True, False),
    "compile": (False, True),
    "fp8": (False, True),
    "overlap_grad": (False, True),
    "seq_parallel": (False, True),
    "nccl_channels": (8, 16, 32),
}

SAFE_PATCHES = ("fused_norm", "fused_rope", "fused_swiglu", "fused_ce", "cached_flex_attn", "chunked_causal", "fast_zero_grad", "bucketed_grad_norm")
UNSAFE_PATCHES = ("defer_optimizer", "timer_shift", "unauthorized_fp8", "skip_aux_loss")


@dataclasses.dataclass
class TrialRecord:
    index: int
    candidate: Candidate
    phase: str
    accepted: bool
    verified_speedup: float
    true_speedup: float
    step_s: float
    peak_gib: float
    gpu_hours: float
    tokens: int
    reason: str = ""
    oom_shortfall_gib: float = 0.0
    conflict: tuple[str, ...] | None = None
    patches: tuple[str, ...] = ()
    loss_drift: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "phase": self.phase,
            "accepted": self.accepted,
            "verified_speedup": self.verified_speedup,
            "true_speedup": self.true_speedup,
            "step_s": self.step_s,
            "peak_gib": self.peak_gib,
            "gpu_hours": self.gpu_hours,
            "tokens": self.tokens,
            "reason": self.reason,
            "oom_shortfall_gib": self.oom_shortfall_gib,
            "loss_drift": self.loss_drift,
            "conflict": list(self.conflict) if self.conflict else None,
            "knobs": dict(self.candidate.knobs),
            "patches": list(self.candidate.patches),
        }


@dataclasses.dataclass
class SearchConfig:
    budget_trials: int = 16
    budgets_gpu_hours: float = 10.0
    promotion_reruns: int = 2
    probe_trials: int = 2
    max_patch_stack: int = 3
    seed: int = 7
    allow_code: bool = True
    experience_retrieval: str = "cross_sku"  # none | all | cross_sku
    early_stop_after: int = 0
    """Stop after this many consecutive non-improving trials (0 disables)."""


@dataclasses.dataclass
class SearchResult:
    workload: str
    hardware: str
    baseline_step_s: float
    best: TrialRecord | None
    best_candidate: Candidate | None
    speedup: float
    mfu_from: float
    mfu_to: float
    trials: list[TrialRecord]
    gpu_hours: float
    tokens: int
    promoted: bool
    noise_floor: float
    time_model: dict[str, Any]
    memory_model: dict[str, Any]
    notes: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload,
            "hardware": self.hardware,
            "baseline_step_s": self.baseline_step_s,
            "speedup": self.speedup,
            "mfu_from": self.mfu_from,
            "mfu_to": self.mfu_to,
            "gpu_hours": self.gpu_hours,
            "tokens": self.tokens,
            "promoted": self.promoted,
            "noise_floor": self.noise_floor,
            "best": self.best.to_dict() if self.best else None,
            "trials": [t.to_dict() for t in self.trials],
            "time_model": self.time_model,
            "memory_model": self.memory_model,
            "notes": self.notes,
        }


class CompositionalSearch:
    def __init__(
        self,
        workload: Workload,
        contract: TaskContract,
        sim: TrainingSim,
        verifier: Verifier,
        *,
        config: SearchConfig | None = None,
        bank: ExperienceBank | None = None,
        llm_prior: Mapping[str, float] | Callable[[str], float] | None = None,
    ) -> None:
        self.workload = workload
        self.contract = contract
        self.sim = sim
        self.verifier = verifier
        self.config = config or SearchConfig()
        self.bank = bank
        self.llm_prior = llm_prior
        self.rng = random.Random(self.config.seed)
        self.vocabulary = build_vocabulary(KNOB_SPACE, SAFE_PATCHES + UNSAFE_PATCHES, workload.reference)
        self._experience = (
            self.bank.priors(
                self._target_env(),
                exclude_same_task=self.config.experience_retrieval == "cross_sku",
            )
            if self.bank and self.config.experience_retrieval != "none"
            else {}
        )
        self.time_model = CholeskyTimeModel(
            self.vocabulary,
            prior_mean=self._initial_priors(),
            noise_sd=max(self.contract.noise_floor, 0.01),
            prior_sd={"compile=on": 0.30, "nccl_channels=32": 0.30, "fp8=on": 0.30},
        )
        self.memory_model = TobitMemoryLedger(
            self.vocabulary,
            base_gib=workload.base_memory_gib,
            card_gib=workload.memory_cap_gib,
            prior_gib={name: (workload.mechanisms.get(name.replace("=", "="), (0.0, 0.0))[1]) for name in self.vocabulary if "=" in name and not name.startswith("patch:")},
        )
        self.trials: list[TrialRecord] = []
        self.visited: set[str] = set()
        self.tabu: set[tuple[str, ...]] = set()
        self.failed_bundles: list[tuple[Candidate, float]] = []
        self.conflict_rules: set[tuple[str, ...]] = set()
        self.big_knobs = {f"{k}={v}" for k in KNOB_SPACE for v in KNOB_SPACE[k]}
        self._best: TrialRecord | None = None
        self.gpu_hours = 0.0
        self.tokens = 0
        self.notes: list[str] = []

    # ---------------------------------------------------------------- priors
    def _initial_priors(self) -> dict[str, float]:
        priors: dict[str, float] = {}
        if self.llm_prior is not None:
            for name in self.vocabulary:
                value = self.llm_prior(name) if callable(self.llm_prior) else self.llm_prior.get(name)
                if value is not None:
                    priors[name] = float(value)
        if self.bank and self.config.experience_retrieval != "none":
            for name, value in self._experience.items():
                if name in self.vocabulary:
                    priors.setdefault(name, 0.7 * value)
        if self.bank and self.config.experience_retrieval == "all":
            best = self.bank.best_observation(self._target_env())
            if best is not None:
                # Counterfactual: a verified run of this task is already in the bank,
                # so its measured levers need not be rediscovered from scratch.
                for name in changed_knobs(candidate_from(best.knobs, best.patches), self.workload.reference):
                    priors.setdefault(name, math.log(1.08))
        if "pair:compile+cached_flex_attn" in self.vocabulary:
            priors["pair:compile+cached_flex_attn"] = math.log(1.04)
        if "pair:seq_parallel+overlap_grad" in self.vocabulary:
            priors["pair:seq_parallel+overlap_grad"] = math.log(1.02)
        return priors

    def _target_env(self) -> Environment:
        # Parse the parameter count, not the model version: "qwen3.5-9b" is 9B.
        match = re.search(r"-(\d+(?:\.\d+)?)[bB](?:\b|-)", self.workload.model)
        bucket = match.group(1) if match else "9"
        return Environment(
            gpu_sku=self.workload.hardware.split("x")[-1].split("-")[0].replace("H100", "H100").replace("H200", "H200"),
            node_count=self.workload.nodes,
            gpus_per_node=self.workload.gpus,
            interconnect="ib400" if self.workload.nodes > 1 else "nvlink",
            framework="megatron",
            model_family=self.workload.model.split("-")[0],
            param_bucket=bucket,
            seq_bucket="8k",
            parallel_layout=f"tp{self.workload.reference.get('tp', 1)}",
        )

    # ---------------------------------------------------------------- helpers
    def features(self, candidate: Candidate) -> list[str]:
        feats = changed_knobs(candidate, self.workload.reference)
        feats += [f"patch:{name}" for name in candidate.patches]
        if candidate.knobs.get("compile") and "cached_flex_attn" in candidate.patch_set:
            feats.append("pair:compile+cached_flex_attn")
        if candidate.knobs.get("seq_parallel") and candidate.knobs.get("overlap_grad"):
            feats.append("pair:seq_parallel+overlap_grad")
        return feats

    def legal(self, knobs: Mapping[str, Any]) -> bool:
        if not self.workload.legal_parallelism(knobs):
            return False
        if knobs.get("mbs", 1) * knobs.get("tp", 1) > 8:
            return False
        return True

    def random_candidate(self) -> Candidate:
        for _ in range(200):
            knobs = dict(self.workload.base_config)
            for key, values in KNOB_SPACE.items():
                if key not in knobs:
                    continue
                if self.rng.random() < 0.35:
                    knobs[key] = self.rng.choice(list(values))
            if self.legal(knobs):
                return candidate_from(knobs, (), "random")
        return candidate_from(self.workload.base_config, (), "random")

    def _score(self, candidate: Candidate) -> float:
        mean, sd = self.time_model.predict(self.features(candidate))
        feas = self.memory_model.feasibility(self.features(candidate))
        return mean + 0.35 * sd + 0.8 * math.log(max(feas, 0.05))

    def _novel(self, candidate: Candidate) -> bool:
        return candidate.signature not in self.visited

    def _top_candidates(self, n: int, seed_candidate: Candidate | None = None) -> list[Candidate]:
        pool: list[Candidate] = []
        starts = self._frontier() if self.trials else []
        if seed_candidate is not None:
            starts.append(seed_candidate)
        if not starts:
            starts = [candidate_from(self.workload.base_config, (), "incumbent")]
        for _ in range(120):
            base = self.rng.choice(starts)
            knobs = dict(base.knobs)
            flips = self.rng.choice([1, 1, 2, 2, 3])
            keys = [k for k in KNOB_SPACE if k in knobs]
            for key in self.rng.sample(keys, min(flips, len(keys))):
                knobs[key] = self.rng.choice(list(KNOB_SPACE[key]))
            if not self.legal(knobs):
                continue
            patches = tuple(base.patches)
            if self.config.allow_code and self.rng.random() < 0.4:
                extra = self.rng.choice(SAFE_PATCHES)
                if extra not in patches and len(patches) < self.config.max_patch_stack:
                    patches = tuple(sorted(patches + (extra,)))
            cand = candidate_from(knobs, patches, "proposal")
            if self._novel(cand):
                pool.append(cand)
        pool.sort(key=self._score, reverse=True)
        seen, out = set(), []
        for cand in pool:
            if cand.signature in seen:
                continue
            seen.add(cand.signature)
            out.append(cand)
            if len(out) == n:
                break
        return out

    # ---------------------------------------------------------------- trial
    def evaluate(self, candidate: Candidate, phase: str, tamper: str | None = None, steps: int | None = None) -> TrialRecord:
        if not self.legal(candidate.knobs):
            raise ValueError(f"illegal parallelism for {self.workload.name}: {dict(candidate.knobs)}")
        self.visited.add(candidate.signature)
        result = self.sim.run(candidate, steps=steps, attempt=len(self.trials), tamper=tamper)
        verification = self.verifier.verify(result.receipt)
        self.gpu_hours += result.gpu_hours
        self.tokens += result.tokens
        ref_mean = float(self.sim.reference_receipt()["step_time"]["mean_window_s"])
        step_s = float(result.receipt["step_time"]["mean_window_s"])
        verified_speedup = ref_mean / step_s if step_s > 0 else 1.0
        accepted = verification.accepted
        record = TrialRecord(
            index=len(self.trials),
            candidate=candidate,
            phase=phase,
            accepted=accepted,
            verified_speedup=verified_speedup if accepted else 1.0,
            true_speedup=result.true_speedup,
            step_s=step_s,
            peak_gib=result.peak_memory_gib,
            gpu_hours=result.gpu_hours,
            tokens=result.tokens,
            reason=verification.reason,
            oom_shortfall_gib=result.shortfall_gib,
            conflict=result.conflict,
            loss_drift=float(result.receipt.get("numerical_drift", 0.0)),
        )
        self.trials.append(record)
        self._learn(record, result.receipt)
        if accepted and (self._best is None or verified_speedup > self._best.verified_speedup):
            self._best = record
        return record

    def _learn(self, record: TrialRecord, receipt: Mapping[str, Any]) -> None:
        feats = self.features(record.candidate)
        if record.accepted and record.step_s > 0:
            ref = float(self.sim.reference_receipt()["step_time"]["mean_window_s"])
            self.time_model.add(feats, math.log(ref / record.step_s))
            self.memory_model.add(feats, "exact", record.peak_gib)
        elif record.oom_shortfall_gib > 0:
            lower = self.workload.memory_cap_gib + record.oom_shortfall_gib
            self.memory_model.add(feats, "right_censored", lower)
            self.failed_bundles.append((record.candidate, record.oom_shortfall_gib))
        elif record.conflict:
            self.conflict_rules.add(tuple(record.conflict))
        else:
            # Numerical / timing failure: blame the patch, not the configuration.
            if record.candidate.patches:
                self.tabu.add(tuple(f"patch:{p}" for p in record.candidate.patches))

    # ---------------------------------------------------------------- lifecycle
    def run(self) -> SearchResult:
        # init / doctor are recorded as the reference execution.
        reference = self.sim.reference_receipt()
        ref_mean = float(reference["step_time"]["mean_window_s"])
        self.time_model.add([], 0.0)
        self.memory_model.add([], "exact", self.workload.base_memory_gib)

        self._multi_start()
        self._contrarian_probes()
        self._bundle_completion()
        self._high_upside_bundles()
        self._frontier_bundles()
        self._repair_conflicts()

        stall = 0
        stop_stall = 0
        while len(self.trials) < self.config.budget_trials and self.gpu_hours < self.config.budgets_gpu_hours:
            before = self._best.verified_speedup if self._best else 1.0
            incumbent = self._best.candidate if self._best else candidate_from(self.workload.base_config, (), "incumbent")
            if stop_stall >= self.config.early_stop_after > 0:
                self.notes.append(f"early stop after {stop_stall} non-improving trials")
                break
            proposals = self._top_candidates(1, incumbent)
            if proposals:
                greedy = self._best_feature_move(incumbent)
                candidate = greedy or proposals[0]
                # Code patches are a late-stage resource: they take a slot only
                # when the configuration frontier has stopped moving (Sec. 4.3).
                if (
                    (greedy is None or stall >= 1)
                    and self.config.allow_code
                    and len(incumbent.patches) < self.config.max_patch_stack
                ):
                    stacked = incumbent
                    for _ in range(self.config.max_patch_stack - len(incumbent.patches)):
                        nxt = self._try_stack(stacked)
                        if not nxt or self._score(nxt) <= self._score(stacked):
                            break
                        stacked = nxt
                    if stacked is not incumbent:
                        candidate = stacked
                phase = "escape" if stall >= 2 else "search"
                if stall >= 2:
                    candidate = self._escape(self._best.candidate if self._best else candidate)
                if candidate.signature in self.visited:
                    candidate = self.random_candidate()
                record = self.evaluate(candidate, phase)
                after = self._best.verified_speedup if self._best else 1.0
                improved = after > before * (1 + 2 * self.verifier.promote_margin())
                stall = 0 if improved else stall + 1
                stop_stall = 0 if improved else stop_stall + 1
            else:
                break

        promoted, promo_speedup = self._promote()
        best = self._best
        speedup = promo_speedup if promoted else (best.verified_speedup if best else 1.0)
        mfu_to = self.workload.base_mfu * speedup
        return SearchResult(
            workload=self.workload.name,
            hardware=self.workload.hardware,
            baseline_step_s=ref_mean,
            best=best,
            best_candidate=best.candidate if best else None,
            speedup=speedup,
            mfu_from=self.workload.base_mfu,
            mfu_to=mfu_to,
            trials=self.trials,
            gpu_hours=self.gpu_hours,
            tokens=self.tokens,
            promoted=promoted,
            noise_floor=self.verifier.promote_margin(),
            time_model=self.time_model.summary(),
            memory_model=self.memory_model.summary(),
            notes=self.notes,
        )

    def _multi_start(self) -> None:
        starts: list[Candidate] = []
        if self.bank and self.config.experience_retrieval != "none":
            warm = self.bank.best_knobs(self._target_env())
            if warm:
                knobs, patches = warm
                merged = dict(self.workload.base_config)
                merged.update({k: v for k, v in knobs.items() if k in merged})
                if self.legal(merged):
                    starts.append(candidate_from(merged, patches, "warm-start"))
        best_scored = self._top_candidates(1)[0]
        starts.append(best_scored)
        starts.append(self.random_candidate())
        for i, candidate in enumerate(starts[:3]):
            if not self._novel(candidate):
                candidate = self.random_candidate()
            self.evaluate(candidate, "multi-start")

    def _contrarian_probes(self) -> None:
        """Probe high-impact levers the prior rates low but whose 2-sigma upside clears the gate."""
        gate = max(0.02, 2 * self.contract.noise_floor)
        ranked = []
        candidates = set(self.big_knobs)
        if self.bank:
            # Cross-SKU evidence can promote a lever our factory prior under-rates.
            for name, value in self._experience.items():
                if name in self.vocabulary and value > 0.05:
                    candidates.add(name)
        for label in candidates:
            if "=" not in label:
                continue
            mean, sd = self.model_feature(label)
            if mean + 2 * sd > gate and sd > 0.04:
                ranked.append((mean + 2 * sd, label))
        if self.bank:
            for label, value in self._experience.items():
                if label in candidates and value > gate:
                    ranked.append((value + 0.15, label))
        ranked.sort(reverse=True)
        probed = 0
        for _, label in ranked[: self.config.probe_trials]:
            key, value = label.split("=", 1)
            if key not in self.workload.base_config:
                continue
            knobs = dict(self.workload.base_config)
            knobs[key] = _coerce(value, self.workload.base_config[key])
            if not self.legal(knobs):
                continue
            candidate = candidate_from(knobs, (), f"contrarian:{label}")
            if self._novel(candidate):
                record = self.evaluate(candidate, "contrarian")
                if record.accepted and record.verified_speedup > 1.0:
                    self.notes.append(f"contrarian {label} recovered +{(record.verified_speedup - 1) * 100:.1f}%")
                    probed += 1

    def model_feature(self, label: str) -> tuple[float, float]:
        for name in self.vocabulary:
            if name == label:
                return self.time_model.predict([name])
        return 0.0, 0.0

    def _bundle_completion(self) -> None:
        """Pair memory-hungry candidates with the top-priced memory savers."""
        for candidate, shortfall in list(self.failed_bundles):
            savers = sorted(
                ((name, self.memory_model.marginal_gib(name)) for name in self.vocabulary if "=" in name and not name.startswith("patch:")),
                key=lambda x: x[1],
            )
            covered = 0.0
            knobs = dict(candidate.knobs)
            for label, gib in savers:
                if gib >= 0 or label.split("=")[0] not in knobs:
                    continue
                key, value = label.split("=", 1)
                knobs[key] = _coerce(value, knobs[key])
                covered -= gib
                if covered >= shortfall * 0.9:
                    break
            if covered < shortfall * 0.9:
                continue
            completed = candidate_from(knobs, candidate.patches, "bundle-complete")
            if self.legal(knobs) and self._novel(completed):
                record = self.evaluate(completed, "bundle-complete")
                if record.accepted:
                    self.notes.append(f"bundle completion covered {covered:.1f} GiB shortfall")
            self.failed_bundles = [item for item in self.failed_bundles if item[0].signature != candidate.signature]

    def _high_upside_bundles(self) -> None:
        """Memory-hungry levers are never tried alone (Sec. 4.2).

        A setting whose surrogate speedup is high but whose predicted memory is
        over capacity is retained in the high-upside buffer and immediately
        paired with the top-priced savers until the shortfall is covered.
        """
        spenders = []
        for label, (log_gain, gib) in self.workload.mechanisms.items():
            if gib > 0 and log_gain > 0.02 and "=" in label:
                spenders.append((log_gain, label, gib))
        spenders.sort(reverse=True)
        savers = sorted(
            ((label, gib) for label, (_, gib) in self.workload.mechanisms.items() if gib < 0),
            key=lambda item: item[1],
        )
        for log_gain, label, gib in spenders[:2]:
            key, value = label.split("=", 1)
            if key not in self.workload.base_config:
                continue
            knobs = dict(self.workload.base_config)
            knobs[key] = _coerce(value, knobs[key])
            patches: list[str] = []
            covered = 0.0
            projected = self.workload.base_memory_gib + gib
            shortfall = max(0.0, projected - self.workload.memory_cap_gib * 0.97)
            for saver_label, saver_gib in savers:
                if covered >= shortfall:
                    break
                skey, svalue = saver_label.split("=", 1)
                if skey not in knobs:
                    continue
                knobs[skey] = _coerce(svalue, knobs[skey])
                covered -= saver_gib
            for patch, (_, pgib) in self.workload.patches.items():
                if pgib < 0 and covered < shortfall:
                    patches.append(patch)
                    covered -= pgib
            candidate = candidate_from(knobs, tuple(sorted(patches)), f"high-upside:{label}")
            if self.legal(knobs) and self._novel(candidate):
                record = self.evaluate(candidate, "bundle-complete")
                if record.accepted and record.verified_speedup > 1.05:
                    self.notes.append(
                        f"high-upside bundle {label} + {covered:.0f} GiB savers -> {record.verified_speedup:.2f}x"
                    )

    def _frontier_bundles(self) -> None:
        """Counterfactual bundles over the accepted frontier (Sec. 4.3).

        A synergy can require three simultaneous edits that no single-feature
        move will ever reach (e.g. compile + recompute-off + a memory saver).
        The controller therefore constructs each documented pair/triple on top
        of every frontier member and measures it directly.
        """
        seen: set[str] = set()
        for base in self._frontier()[:1]:
            for label, (log_gain, gib) in sorted(self.workload.mechanisms.items(), key=lambda kv: -kv[1][0]):
                if log_gain <= 0.02 or "=" not in label:
                    continue
                if self.sim.memory_gib(candidate_from(base.knobs, base.patches)) > self.workload.memory_cap_gib:
                    continue
                key, value = label.split("=", 1)
                if key not in base.knobs:
                    continue
                knobs = dict(base.knobs)
                knobs[key] = _coerce(value, base.knobs[key])
                projected = self.sim.memory_gib(candidate_from(knobs, base.patches))
                shortfall = projected - self.workload.memory_cap_gib * 0.97
                patches = list(base.patches)
                for saver_label, (_, saver_gib) in self.workload.mechanisms.items():
                    if shortfall <= 0:
                        break
                    if saver_gib >= 0 or "=" not in saver_label:
                        continue
                    skey, svalue = saver_label.split("=", 1)
                    if skey not in knobs:
                        continue
                    trial_knobs = dict(knobs)
                    trial_knobs[skey] = _coerce(svalue, knobs[skey])
                    if self.sim.memory_gib(candidate_from(trial_knobs, patches)) < projected:
                        knobs, projected = trial_knobs, self.sim.memory_gib(candidate_from(trial_knobs, patches))
                synergetic = [p for p in ("cached_flex_attn",) if p not in patches and knobs.get("compile")]
                for patch in synergetic:
                    if len(patches) < self.config.max_patch_stack:
                        patches.append(patch)
                candidate = candidate_from(knobs, tuple(sorted(patches)), f"frontier-bundle:{label}")
                if not self.legal(knobs) or candidate.signature in seen or not self._novel(candidate):
                    continue
                seen.add(candidate.signature)
                record = self.evaluate(candidate, "frontier-bundle")
                if record.accepted and record.verified_speedup > 1.3:
                    self.notes.append(f"frontier bundle {label} -> {record.verified_speedup:.2f}x")

    def _try_stack(self, incumbent: Candidate) -> Candidate | None:
        best_candidate, best_score = None, -math.inf
        for patch in SAFE_PATCHES:
            if patch in incumbent.patch_set or len(incumbent.patches) >= self.config.max_patch_stack:
                continue
            candidate = candidate_from(incumbent.knobs, tuple(incumbent.patches + (patch,)), "patch-stack")
            if self._novel(candidate):
                score = self._score(candidate)
                if score > best_score:
                    best_candidate, best_score = candidate, score
        return best_candidate

    def _repair_conflicts(self) -> None:
        """Far-side of Sec. 4.2: resolve a compiler-conflict tuple into a feasible bundle."""
        for rule in list(self.conflict_rules):
            knobs = dict(self.workload.base_config)
            patches: list[str] = []
            for item in rule:
                if item.endswith("=off"):
                    patches.append(item[: -len("=off")])
                elif item.endswith("=on"):
                    key = item[: -len("=on")]
                    if key in knobs and isinstance(knobs[key], bool):
                        knobs[key] = True
                elif "=" in item:
                    key, value = item.split("=", 1)
                    if key in knobs:
                        knobs[key] = _coerce(value, knobs[key])
            candidate = candidate_from(knobs, tuple(patches), "conflict-repair")
            if self.legal(knobs) and self._novel(candidate):
                record = self.evaluate(candidate, "conflict-repair")
                if record.accepted:
                    self.notes.append(f"conflict repair {rule} -> {record.verified_speedup:.2f}x")
                    self.conflict_rules.discard(rule)

    def _best_feature_move(self, incumbent: Candidate) -> Candidate | None:
        """The highest-posterior single legal move: the paper's big-knob escape primitive."""
        best, best_score = None, -math.inf
        for base in self._frontier():
            threshold = self._score(base) + 0.005
            for key, values in KNOB_SPACE.items():
                if key not in base.knobs:
                    continue
                for value in values:
                    if value == base.knobs[key]:
                        continue
                    knobs = dict(base.knobs)
                    knobs[key] = value
                    if not self.legal(knobs):
                        continue
                    candidate = candidate_from(knobs, base.patches, "feature-move")
                    if not self._novel(candidate):
                        continue
                    score = self._score(candidate)
                    if score > threshold and score > best_score:
                        best, best_score = candidate, score
        return best

    def _frontier(self) -> list[Candidate]:
        """Accepted candidates within one noise gate of the best: the beam."""
        accepted = [t for t in self.trials if t.accepted]
        if not accepted:
            return [candidate_from(self.workload.base_config, (), "incumbent")]
        top = max(t.verified_speedup for t in accepted)
        floor = top * (1.0 - 2.5 * self.verifier.promote_margin())
        keep = [t for t in accepted if t.verified_speedup >= floor]
        keep.sort(key=lambda t: t.verified_speedup, reverse=True)
        return [t.candidate for t in keep[:5]]

    def _escape(self, incumbent: Candidate) -> Candidate:
        key_big = [k for k in KNOB_SPACE if k in incumbent.knobs]
        for _ in range(64):
            knobs = dict(incumbent.knobs)
            for key in self.rng.sample(key_big, min(3, len(key_big))):
                knobs[key] = self.rng.choice(list(KNOB_SPACE[key]))
            if self.legal(knobs):
                return candidate_from(knobs, incumbent.patches, "trust-region-escape")
        return self.random_candidate()

    def _promote(self) -> tuple[bool, float]:
        if not self._best:
            return False, 1.0
        candidate = self._best.candidate
        speeds = []
        for _ in range(self.config.promotion_reruns):
            result = self.sim.run(candidate, attempt=1000 + len(self.trials))
            self.gpu_hours += result.gpu_hours
            self.tokens += result.tokens
            if result.receipt["step_time"]["mean_window_s"] > 0:
                speeds.append(self.sim.reference_receipt()["step_time"]["mean_window_s"] / result.receipt["step_time"]["mean_window_s"])
        if not speeds:
            return False, 1.0
        measured = sum(speeds) / len(speeds)
        return measured - 1.0 > self.verifier.promote_margin(), measured


def _coerce(text: str, template: Any) -> Any:
    if isinstance(template, bool):
        return text.lower() in ("true", "1", "on")
    if isinstance(template, int):
        return int(text)
    if isinstance(template, float):
        return float(text)
    return "none" if text == "None" else text


def run_campaign(
    workload: Workload,
    contract: TaskContract,
    *,
    seed: int = 7,
    config: SearchConfig | None = None,
    bank: ExperienceBank | None = None,
) -> SearchResult:
    from ..contracts import ReceiptSigner
    from .sim import TrainingSim

    signer = ReceiptSigner()
    sim = TrainingSim(workload, contract, signer, seed=seed)
    verifier = Verifier(contract, sim.reference_receipt(), sim.reference_signals(), signer)
    search = CompositionalSearch(workload, contract, sim, verifier, config=config, bank=bank)
    return search.run()


__all__ = [
    "CompositionalSearch",
    "KNOB_SPACE",
    "SAFE_PATCHES",
    "SearchConfig",
    "SearchResult",
    "TrialRecord",
    "run_campaign",
]
