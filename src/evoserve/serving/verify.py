"""Verification for serving receipts.

The training verifier answers "did the optimizer take the promised step?".
This verifier answers the inference questions: did the server stay up, did
every request succeed, was the launch configuration what we asked for, and is
the measured difference larger than the paired noise?
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from typing import Any, Mapping, Sequence

from ..contracts import ReceiptSigner, digest
from .vllm import candidate_args


LAYERS = {
    1: "execution",
    2: "workload",
    3: "configuration",
    4: "quality",
    5: "timing",
}


@dataclasses.dataclass(frozen=True)
class ServingVerdict:
    invariant_id: str
    layer: int
    passed: bool
    detail: str = ""
    mode: str = "always"

    @property
    def layer_name(self) -> str:
        return LAYERS[self.layer]


@dataclasses.dataclass
class ServingVerification:
    accepted: bool
    verdicts: list[ServingVerdict]
    first_failed_layer: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "first_failed_layer": self.first_failed_layer,
            "reason": self.reason,
            "verdicts": [dataclasses.asdict(v) for v in self.verdicts],
        }


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def tpot_samples(benchmark: Mapping[str, Any]) -> list[float]:
    """Per-request time per output token (excluding the first token)."""

    itls = benchmark.get("itls") or []
    return [float(sum(row)) / len(row) for row in itls if row]


def _cv(values: Sequence[float]) -> float:
    clean = [x for x in values if x > 0]
    if len(clean) < 2:
        return 0.0
    mean = statistics.fmean(clean)
    return statistics.pstdev(clean) / mean if mean else math.inf


class ServingVerifier:
    """Reject receipts that misrepresent a serving experiment.

    ``baseline`` is a previously accepted receipt for the same workload. It is
    used for paired timing comparisons and for the quality gate, never for
    changing what the candidate was allowed to run.
    """

    def __init__(
        self,
        *,
        model: str,
        expected_knobs: Mapping[str, Any],
        input_len: int,
        output_len: int,
        num_prompts: int,
        max_failure_rate: float = 0.0,
        max_ttft_regression: float = 0.20,
        max_tpot_regression: float = 0.20,
        require_real_backend: bool = True,
        signer: ReceiptSigner | None = None,
        baseline: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.expected_knobs = dict(expected_knobs)
        self.input_len = input_len
        self.output_len = output_len
        self.num_prompts = num_prompts
        self.max_failure_rate = max_failure_rate
        self.max_ttft_regression = max_ttft_regression
        self.max_tpot_regression = max_tpot_regression
        self.require_real_backend = require_real_backend
        self.signer = signer
        self.baseline = baseline

    def verify(self, receipt: Mapping[str, Any]) -> ServingVerification:
        verdicts: list[ServingVerdict] = []
        signed = self.signer is not None and self.signer.verify(receipt)
        bench = receipt.get("benchmark") or {}
        inv = receipt.get("invariants") or {}

        def add(invariant_id: str, layer: int, passed: bool, detail: str = "", mode: str = "always") -> None:
            verdicts.append(ServingVerdict(invariant_id, layer, passed, detail, mode))

        if self.require_real_backend:
            add(
                "real_backend",
                1,
                receipt.get("backend") == "vllm",
                f"backend {receipt.get('backend')!r}; real measurements require 'vllm'",
            )
        completed = int(bench.get("completed", 0))
        failed = int(bench.get("failed", 0))
        attempted = completed + failed
        failure_rate = failed / attempted if attempted else 1.0
        add(
            "server_completed_requests",
            1,
            attempted > 0 and completed == self.num_prompts,
            f"{completed}/{self.num_prompts} completed, {failed} failed",
        )
        add(
            "failure_rate",
            1,
            failure_rate <= self.max_failure_rate,
            f"{failure_rate:.2%} <= {self.max_failure_rate:.2%}",
        )
        add(
            "positive_throughput",
            1,
            float(bench.get("output_throughput", 0.0)) > 0.0 and float(bench.get("request_throughput", 0.0)) > 0.0,
            "output and request throughput are positive",
        )

        add(
            "same_model",
            2,
            receipt.get("model") == self.model and inv.get("model") == self.model,
            f"model {receipt.get('model')!r}",
        )
        add(
            "same_workload",
            2,
            inv.get("input_len") == self.input_len
            and inv.get("output_len") == self.output_len
            and inv.get("num_prompts") == self.num_prompts,
            f"in={inv.get('input_len')} out={inv.get('output_len')} n={inv.get('num_prompts')}",
        )
        add(
            "knobs_unchanged",
            2,
            receipt.get("knobs") == self.expected_knobs
            and receipt.get("knob_digest") == digest(self.expected_knobs),
            f"knobs digest {receipt.get('knob_digest')}",
        )

        added = list(receipt.get("candidate_flags") or ())
        want = candidate_args(self.expected_knobs)
        missing_flags = [flag for flag in want if flag not in added]
        unexpected = [flag for flag in added if flag not in want]
        add(
            "candidate_flags_matched",
            3,
            not missing_flags and not unexpected,
            f"missing={missing_flags} unexpected={unexpected}",
        )
        add(
            "benchmark_compatible",
            3,
            "mean_ttft_ms" in bench and "mean_tpot_ms" in bench,
            "receipt carries vLLM benchmark fields",
        )

        bad_outputs = sum(1 for row in bench.get("itls") or () if not row)
        add(
            "generated_tokens",
            4,
            bad_outputs == 0,
            f"{bad_outputs} requests generated no usable inter-token samples",
        )
        ttft_p95 = _quantile([float(x) for x in bench.get("ttfts") or ()], 0.95)
        add(
            "ttft_tail",
            4,
            ttft_p95 < 60_000.0,
            f"p95 TTFT {ttft_p95:.1f} ms",
            mode="info",
        )

        samples = tpot_samples(bench)
        cvs = _cv(samples)
        add(
            "paired_noise_reported",
            5,
            True,
            f"TPOT CV {cvs:.4f} over {len(samples)} requests",
            mode="info",
        )
        if self.baseline is not None:
            base = self.baseline.get("benchmark") or {}
            base_tpot = float(base.get("mean_tpot_ms", 0.0))
            base_ttft = float(base.get("mean_ttft_ms", 0.0))
            tpot = float(bench.get("mean_tpot_ms", 0.0))
            ttft = float(bench.get("mean_ttft_ms", 0.0))
            add(
                "no_ttft_regression",
                5,
                base_ttft <= 0 or ttft <= base_ttft * (1.0 + self.max_ttft_regression),
                f"single-run TTFT {ttft:.1f} vs baseline {base_ttft:.1f} ms; "
                "promotion uses the repeat median",
                mode="info",
            )
            add(
                "no_tpot_regression",
                5,
                base_tpot <= 0 or tpot <= base_tpot * (1.0 + self.max_tpot_regression),
                f"single-run TPOT {tpot:.2f} vs baseline {base_tpot:.2f} ms; "
                "promotion uses the repeat median",
                mode="info",
            )

        first = next((v for v in verdicts if not v.passed and v.mode != "info"), None)
        accepted = first is None and signed
        reason = "verified" if accepted else ("unsigned receipt" if first is None else f"{first.invariant_id}: {first.detail}")
        return ServingVerification(accepted, verdicts, first.layer if first else None, reason)


def campaign_decision(
    receipts: Sequence[Mapping[str, Any]],
    *,
    baseline: Mapping[str, Any],
    min_relative_gain: float = 0.02,
    max_ttft_regression: float = 0.20,
    max_tpot_ms: float | None = None,
) -> dict[str, Any]:
    """Choose a winner only when a median gain clears the measured noise.

    Serving has two goals that answer different operator questions:

    * throughput — tokens/s the deployment can sustain (higher is better);
    * latency — inter-token time a single request sees (lower is better).

    Scoring only TPOT silently rejects batching: raising ``max_num_seqs``
    doubles aggregate throughput while per-request TPOT moves by a few percent.
    This decision therefore promotes on the *larger* of the throughput gain and
    the TPOT gain, but only when both latency guardrails still hold, so a
    latency-only regression can never buy a promotion and a throughput win
    cannot be paid for with an out-of-budget TTFT or TPOT blow-up.

    Every number is a median over repeated runs, so one lucky run cannot
    promote a candidate.
    """

    baseline_bench = baseline.get("benchmark") or {}
    base_tpot = float(baseline_bench.get("mean_tpot_ms", 0.0))
    base_ttft = float(baseline_bench.get("mean_ttft_ms", 0.0))
    base_tps = float(baseline_bench.get("output_throughput", 0.0))
    rows = []
    for receipt in receipts:
        bench = receipt.get("benchmark") or {}
        samples = tpot_samples(bench)
        rows.append(
            {
                "tpot_ms": float(bench.get("mean_tpot_ms", 0.0)),
                "ttft_ms": float(bench.get("mean_ttft_ms", 0.0)),
                "throughput": float(bench.get("output_throughput", 0.0)),
                "cv": _cv(samples),
                "knobs": receipt.get("knobs"),
            }
        )
    if not rows:
        return {
            "promote": False,
            "reason": "no receipts",
            "baseline_tpot_ms": base_tpot,
            "baseline_output_throughput": base_tps,
            "runs": rows,
        }
    tpot_median = statistics.median(row["tpot_ms"] for row in rows)
    ttft_median = statistics.median(row["ttft_ms"] for row in rows)
    tps_median = statistics.median(row["throughput"] for row in rows)
    tpot_gain = (base_tpot - tpot_median) / base_tpot if base_tpot > 0 else 0.0
    tps_gain = (tps_median - base_tps) / base_tps if base_tps > 0 else 0.0
    spread = max(
        _cv([row["tpot_ms"] for row in rows]),
        _cv([row["throughput"] for row in rows]),
    )
    # Report whichever objective actually moved, so the receipt explains the
    # promotion instead of showing a near-zero "gain" next to a 2x win.
    gain = max(tpot_gain, tps_gain)
    objective = "throughput" if tps_gain >= tpot_gain else "tpot"
    ttft_ok = base_ttft <= 0 or ttft_median <= base_ttft * (1.0 + max_ttft_regression)
    tpot_ok = base_tpot <= 0 or tpot_median <= base_tpot * (1.0 + max_ttft_regression)
    slo_tpot_ok = max_tpot_ms is None or tpot_median <= max_tpot_ms
    promote = (
        base_tpot > 0
        and base_tps > 0
        and gain >= max(min_relative_gain, spread)
        and ttft_ok
        and tpot_ok
        and slo_tpot_ok
    )
    if not ttft_ok:
        reason = "median TTFT regressed"
    elif not tpot_ok:
        reason = "median TPOT regressed"
    elif not slo_tpot_ok:
        reason = f"median TPOT {tpot_median:.1f} ms exceeds SLO {max_tpot_ms:.1f} ms"
    elif promote:
        reason = f"median {objective} gain clears noise"
    else:
        reason = "gain does not clear noise"
    return {
        "promote": promote,
        "reason": reason,
        "objective": objective,
        "baseline_tpot_ms": base_tpot,
        "baseline_ttft_ms": base_ttft,
        "baseline_output_throughput": base_tps,
        "median_tpot_ms": tpot_median,
        "median_ttft_ms": ttft_median,
        "median_output_throughput": tps_median,
        "relative_gain": gain,
        "tpot_gain": tpot_gain,
        "throughput_gain": tps_gain,
        "run_spread_cv": spread,
        "slo_tpot_ms": max_tpot_ms,
        "slo_tpot_ok": slo_tpot_ok,
        "runs": rows,
    }


__all__ = [
    "LAYERS",
    "ServingVerdict",
    "ServingVerification",
    "ServingVerifier",
    "campaign_decision",
    "tpot_samples",
]
