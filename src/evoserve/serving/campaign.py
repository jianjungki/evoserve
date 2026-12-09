"""End-to-end inference RSI campaign against a real vLLM server."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..contracts import ReceiptSigner
from .evolution import merge_knobs
from .verify import ServingVerifier, campaign_decision
from .vllm import (
    DisplayNameServer,
    ServingError,
    ServingReceipt,
    VLLMBackend,
    verify_speculative_equivalence,
)


@dataclasses.dataclass(frozen=True)
class CampaignConfig:
    model: str
    baseline: Mapping[str, Any]
    candidates: Sequence[Mapping[str, Any]]
    num_prompts: int = 128
    input_len: int = 1024
    output_len: int = 128
    repeats: int = 2
    max_failure_rate: float = 0.0
    max_ttft_regression: float = 0.20
    launcher: Sequence[str] = ("vllm",)
    out: Path = Path("results/serving")
    token_equivalence: bool = True


def run_campaign(config: CampaignConfig, *, signer: ReceiptSigner | None = None) -> dict[str, Any]:
    """Measure each candidate on real vLLM, verify, and decide from repeats."""

    if config.repeats < 2:
        raise ValueError("at least two repeats are required to separate gain from noise")
    if signer is None:
        raise ValueError("a persistent signer is required; run_campaign will not create a throwaway key")
    config.out.mkdir(parents=True, exist_ok=True)
    is_mock = "fake_server" in " ".join(config.launcher) or tuple(config.launcher) == ("mock",)
    backend: VLLMBackend = (
        DisplayNameServer(model=config.model, log_dir=config.out / "logs", signer=signer)
        if is_mock
        else VLLMBackend(
            model=config.model,
            launcher=tuple(config.launcher),
            log_dir=config.out / "logs",
            signer=signer,
        )
    )
    baseline_receipt = dict(config.baseline)
    base_verifier = ServingVerifier(
        model=config.model,
        expected_knobs=baseline_receipt.get("knobs") or {},
        input_len=config.input_len,
        output_len=config.output_len,
        num_prompts=config.num_prompts,
        max_failure_rate=config.max_failure_rate,
        require_real_backend=not is_mock,
        signer=signer,
    )
    base_check = base_verifier.verify(baseline_receipt)
    if not base_check.accepted:
        raise ValueError(f"baseline receipt rejected: {base_check.reason}")

    results = []
    for candidate in config.candidates:
        # A candidate is an *edit* to the baseline launch, not a whole command.
        # Without this, every candidate silently dropped baseline settings such
        # as ``language_model_only`` or ``served_model_name``.
        knobs = merge_knobs(baseline_receipt.get("knobs") or {}, candidate)
        receipts: list[ServingReceipt] = []
        verifications = []
        try:
            receipts = backend.run_repeated(
                knobs,
                repeats=config.repeats,
                num_prompts=config.num_prompts,
                input_len=config.input_len,
                output_len=config.output_len,
            )
            token_check = (
                {"required": False, "passed": True, "reason": "mock backend"}
                if is_mock
                else verify_speculative_equivalence(backend, knobs, enabled=config.token_equivalence)
            )
        except ServingError as exc:
            # A launch that cannot come up (OOM, unsupported flag) is a measured
            # outcome. Reporting it must not discard the other arms' receipts.
            results.append(
                {
                    "knobs": dict(knobs),
                    "verified": False,
                    "verifications": [],
                    "receipts": [],
                    "decision": {"promote": False, "reason": f"launch failed: {exc}"},
                    "token_equivalence": {"required": False, "passed": False},
                    "error": str(exc),
                }
            )
            continue
        for receipt in receipts:
            verify = ServingVerifier(
                model=config.model,
                expected_knobs=knobs,
                input_len=config.input_len,
                output_len=config.output_len,
                num_prompts=config.num_prompts,
                max_failure_rate=config.max_failure_rate,
                require_real_backend=not is_mock,
                signer=signer,
                baseline=baseline_receipt,
            ).verify(receipt.receipt)
            verifications.append(verify.to_dict())
        decision = campaign_decision(
            [r.receipt for r in receipts],
            baseline=baseline_receipt,
            max_ttft_regression=config.max_ttft_regression,
        )
        if not token_check["passed"]:
            decision.update(promote=False, reason="speculative token equivalence did not pass")
        results.append(
            {
                "knobs": dict(knobs),
                "verified": all(v["accepted"] for v in verifications) and token_check["passed"],
                "verifications": verifications,
                "token_equivalence": token_check,
                "receipts": [r.receipt for r in receipts],
                "decision": decision,
            }
        )

    eligible = [row for row in results if row["verified"] and row["decision"]["promote"]]
    winner = max(eligible, key=lambda row: row["decision"]["relative_gain"]) if eligible else None
    payload = {
        "schema": "evoserve-serving-campaign-v1",
        "model": config.model,
        "baseline": baseline_receipt,
        "baseline_verification": base_check.to_dict(),
        "config": {
            "num_prompts": config.num_prompts,
            "input_len": config.input_len,
            "output_len": config.output_len,
            "repeats": config.repeats,
            "token_equivalence": config.token_equivalence,
        },
        "candidates": results,
        "winner": winner,
    }
    out_path = config.out / "campaign.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    payload["out"] = str(out_path)
    return payload
