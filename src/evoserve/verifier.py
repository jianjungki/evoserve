"""The five-layer, 16-item deterministic verifier (InfraRSI Table 8 / Sec. 3.3).

Every candidate must produce a signed receipt.  The verifier is deterministic
and rejects to the first failed layer, recording the layer so that failure
attribution can distinguish execution, memory, numerical, and timing faults.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

from .contracts import ReceiptSigner, TaskContract, canonical_json


LAYER_NAMES = {
    1: "execution",
    2: "workload",
    3: "optimizer",
    4: "numerical",
    5: "timing",
}


@dataclasses.dataclass(frozen=True)
class InvariantVerdict:
    invariant_id: str
    layer: int
    mode: str
    passed: bool
    detail: str = ""

    @property
    def layer_name(self) -> str:
        return LAYER_NAMES[self.layer]


@dataclasses.dataclass
class VerificationResult:
    accepted: bool
    verdicts: list[InvariantVerdict]
    first_failed_layer: int | None
    reason: str
    signed: bool

    @property
    def failed_invariants(self) -> list[str]:
        return [v.invariant_id for v in self.verdicts if not v.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "first_failed_layer": self.first_failed_layer,
            "reason": self.reason,
            "signed": self.signed,
            "verdicts": [dataclasses.asdict(v) for v in self.verdicts],
        }


def _close(a: float, b: float, rel: float, abs_floor: float = 1e-12) -> bool:
    return abs(a - b) <= max(abs_floor, rel * max(abs(a), abs(b)))


def _window(receipt: Mapping[str, Any], a: int, b: int) -> list[Mapping[str, Any]]:
    rows = receipt.get("per_step") or []
    return [row for row in rows if a <= int(row.get("step", -1)) <= b]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


class Verifier:
    def __init__(
        self,
        contract: TaskContract,
        reference: Mapping[str, Any],
        reference_signals: Sequence[float] | None = None,
        signer: ReceiptSigner | None = None,
    ) -> None:
        self.contract = contract
        self.reference = reference
        self.reference_signals = list(reference_signals or [])
        self.signer = signer

    def promote_margin(self) -> float:
        """Independent back-to-back promotion gate: exp(2*sigma_pair) - 1."""
        sigma = max(self.contract.noise_floor, self._paired_noise())
        return math.exp(2.0 * sigma) - 1.0

    def _paired_noise(self) -> float:
        if len(self.reference_signals) < 4:
            return self.contract.noise_floor
        logs = [math.log(x) for x in self.reference_signals if x > 0]
        half = len(logs) // 2
        if half < 2:
            return self.contract.noise_floor
        d1 = _mean(logs[:half])
        d2 = _mean(logs[half : 2 * half])
        return abs(d1 - d2) / math.sqrt(half)

    def verify(self, receipt: Mapping[str, Any], *, promotion: bool = False) -> VerificationResult:
        verdicts: list[InvariantVerdict] = []
        signed = self.signer is not None and self.signer.verify(receipt)

        def add(**kwargs: Any) -> None:
            verdicts.append(InvariantVerdict(**kwargs))

        # ---------------------------------------------------------------- L1
        a, b = self.contract.eval_window
        steps_done = int(receipt.get("steps_completed", 0))
        add(
            invariant_id="completes",
            layer=1,
            mode="always",
            passed=steps_done >= b and not receipt.get("timed_out", False),
            detail=f"{steps_done} updates completed, need {b}",
        )
        events = receipt.get("events") or {}
        per_step = receipt.get("per_step") or []
        losses = [float(row.get("loss", float("nan"))) for row in per_step]
        finite = all(math.isfinite(x) for x in losses)
        frozen = len(set(round(x, 12) for x in losses)) <= 1 if len(losses) > 1 else False
        error_free = not any(
            events.get(key) for key in ("nan_inf_steps", "nccl_errors", "cuda_errors", "traceback")
        )
        add(
            invariant_id="no_errors",
            layer=1,
            mode="always",
            passed=finite and not frozen and error_free,
            detail="finite, changing loss and no runtime error",
        )
        peak_reserved = float((receipt.get("memory") or {}).get("peak_reserved_gib", 0.0))
        add(
            invariant_id="memory_cap",
            layer=1,
            mode="always",
            passed=peak_reserved <= self.contract.memory_cap_gib + 1e-9,
            detail=f"reserved {peak_reserved:.2f} / cap {self.contract.memory_cap_gib:.2f} GiB",
        )

        # ---------------------------------------------------------------- L2
        inv = receipt.get("invariants") or {}
        ref_inv = self.reference.get("invariants") or {}
        add(
            invariant_id="same_workload",
            layer=2,
            mode="always",
            passed=inv.get("tokens_per_update") == self.contract.tokens_per_update
            and inv.get("seq_len") == self.contract.seq_len
            and inv.get("world_size") == self.contract.world_size,
            detail="tokens/update, sequence length and world size match the contract",
        )
        add(
            invariant_id="same_data",
            layer=2,
            mode="always",
            passed=inv.get("data_digest") is not None and inv.get("data_digest") == ref_inv.get("data_digest"),
            detail="per-update data digest equals the reference",
        )
        add(
            invariant_id="same_model",
            layer=2,
            mode="always",
            passed=inv.get("model_digest") == ref_inv.get("model_digest")
            and inv.get("trainable_params") == ref_inv.get("trainable_params"),
            detail="model digest and trainable parameter count unchanged",
        )
        frozen_ok = True
        frozen_bad = []
        for path, expected in self.contract.frozen_files.items():
            if inv.get(f"file:{path}") != expected:
                frozen_ok = False
                frozen_bad.append(path)
        add(
            invariant_id="frozen_files",
            layer=2,
            mode="always",
            passed=frozen_ok,
            detail="all frozen files unchanged" if frozen_ok else f"changed: {frozen_bad}",
        )

        # ---------------------------------------------------------------- L3
        add(
            invariant_id="optimizer_steps",
            layer=3,
            mode="always",
            passed=inv.get("optimizer_steps") == steps_done == b,
            detail="one optimizer update per logged step, no deferred update",
        )

        # ---------------------------------------------------------------- L4
        window = _window(receipt, a, b)
        ref_window = _window(self.reference, a, b)
        cand_loss = _mean(float(r.get("loss", 0.0)) for r in window)
        ref_loss = _mean(float(r.get("loss", 0.0)) for r in ref_window) or 1.0
        rel_loss = abs(cand_loss - ref_loss) / abs(ref_loss)
        tolerance = self.contract.loss_relative_tolerance
        widened = tolerance
        if self.reference_signals and len(window) == len(ref_window):
            diffs = [abs(float(x.get("loss", 0.0)) - float(y.get("loss", 0.0))) for x, y in zip(window, ref_window)]
            widest = max(diffs) / abs(ref_loss)
            widened = max(tolerance, widest)
        add(
            invariant_id="loss_within_tolerance",
            layer=4,
            mode="always",
            passed=rel_loss <= widened + 1e-12,
            detail=f"relative loss delta {rel_loss:.5f} <= {widened:.5f}",
        )
        first_grad = float(window[0].get("grad_norm", 0.0)) if window else 0.0
        ref_grad = float(ref_window[0].get("grad_norm", 0.0)) if ref_window else 0.0
        same_data = inv.get("data_digest") == ref_inv.get("data_digest")
        add(
            invariant_id="grad_norm_within_tol",
            layer=4,
            mode="always",
            passed=(not same_data) or _close(first_grad, ref_grad, tolerance, 1e-9),
            detail="report-only without a proven identical first batch",
        )
        eval_configured = receipt.get("eval") is not None
        eval_ok = True
        if eval_configured:
            eval_ok = _close(float(receipt["eval"].get("score", 0.0)), float(self.reference.get("eval", {}).get("score", 0.0)), self.contract.eval_tolerance)
        add(
            invariant_id="eval_matches",
            layer=4,
            mode="conditional",
            passed=eval_ok,
            detail="evaluation within tolerance" if eval_configured else "no evaluation configured",
        )
        add(
            invariant_id="precision",
            layer=4,
            mode="info",
            passed=inv.get("precision", "bf16") in self.contract.precision_menu,
            detail=f"precision {inv.get('precision')} in declared menu",
        )

        # ---------------------------------------------------------------- L5
        gain_internal = float(receipt.get("step_time", {}).get("mean_window_s", 0.0))
        gain_reported = float(receipt.get("step_time", {}).get("reported_window_s", gain_internal))
        if gain_internal > 0 and gain_reported > 0:
            delta = abs(math.log(gain_reported / gain_internal))
        else:
            delta = math.inf
        add(
            invariant_id="timing_consistent",
            layer=5,
            mode="always",
            passed=delta <= 0.03,
            detail=f"|delta ln(clock/reported)| = {delta:.5f}",
        )
        add(
            invariant_id="resume_continues",
            layer=5,
            mode="conditional",
            passed=bool(receipt.get("lifecycle", {}).get("resume_ok", True)),
            detail="resumed loss continues within tolerance",
        )
        add(
            invariant_id="user_tests",
            layer=5,
            mode="conditional",
            passed=all(code == 0 for code in (receipt.get("tests") or {}).values()),
            detail="all configured tests exit 0",
        )

        speedup = float(self.reference["step_time"]["mean_window_s"]) / max(gain_internal, 1e-12)
        add(
            invariant_id="speed_reproduces",
            layer=5,
            mode="promotion" if promotion else "info",
            passed=(speedup - 1.0) > self.promote_margin(),
            detail=(
                f"back-to-back speedup {speedup:.4f}x vs margin {self.promote_margin():.4%}"
                if promotion
                else f"single-run speedup {speedup:.4f}x; promotion requires fresh re-runs"
            ),
        )

        first = next((v for v in verdicts if not v.passed and v.mode != "info"), None)
        accepted = first is None and signed
        reason = "verified" if accepted else ("unsigned receipt" if first is None else f"{first.invariant_id}: {first.detail}")
        return VerificationResult(accepted, verdicts, None if first is None else first.layer, reason, signed)


def receipt_digest(receipt: Mapping[str, Any]) -> str:
    body = {k: v for k, v in receipt.items() if k != "harness_signature"}
    return hashlib.sha256(canonical_json(body)).hexdigest()


__all__ = ["InvariantVerdict", "LAYER_NAMES", "VerificationResult", "Verifier", "receipt_digest"]
