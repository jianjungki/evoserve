"""Ablations mirroring InfraRSI Tables 5-6 and TKCC Figure 5."""

from __future__ import annotations

import dataclasses
import math
import statistics
from typing import Any

from .contracts import TaskContract
from .infrarsi.experience import seed_bank_from_table
from .infrarsi.search import SearchConfig, run_campaign
from .infrarsi.sim import WORKLOADS, Candidate, TrainingSim
from .tkcc.loop import TKCCConfig, run_tkcc


def _contract(workload, tolerance: float = 0.03) -> TaskContract:
    return TaskContract(
        task_id=f"abl-{workload.model}",
        workload=workload.name,
        model=workload.model,
        hardware=workload.hardware,
        nodes=workload.nodes,
        gpus_per_node=workload.gpus,
        tokens_per_update=1_048_576,
        seq_len=4096,
        precision_menu=("bf16",),
        loss_relative_tolerance=tolerance,
        eval_window=(11, 30),
        memory_cap_gib=workload.memory_cap_gib,
    )


def tolerance_ablation(trials: int = 16) -> dict[str, Any]:
    wl = WORKLOADS["qwen3.5-9b"]
    rows = []
    for name, tol in (("strict 0.10%", 0.001), ("default 3.00%", 0.03), ("relaxed 50.00%", 0.50)):
        result = run_campaign(wl, _contract(wl, tol), config=SearchConfig(budget_trials=trials, seed=11))
        rows.append({"setting": name, "speedup": result.speedup, "trials": len(result.trials),
                     "gpu_hours": result.gpu_hours, "valid": sum(t.accepted for t in result.trials)})
    return {"paper_table": "InfraRSI Table 6 Part B", "rows": rows}


def transfer_ablation(trials: int = 14) -> dict[str, Any]:
    wl = WORKLOADS["qwen3.5-9b"]
    contract = _contract(wl)
    bank = seed_bank_from_table()
    arms = {}
    for name, cfg, use_bank in (
        ("cold start", SearchConfig(budget_trials=trials, seed=5, experience_retrieval="none"), None),
        ("all experience", SearchConfig(budget_trials=trials, seed=5, experience_retrieval="all"), bank),
        ("cross-SKU", SearchConfig(budget_trials=trials, seed=5, experience_retrieval="cross_sku"), bank),
    ):
        result = run_campaign(wl, contract, config=cfg, bank=use_bank)
        peak = max(t.verified_speedup for t in result.trials)
        # Table 5 measures trials to 90% of the peak *log*-speedup. With a small
        # budget a single lucky trial can also make the cold arm look fastest,
        # so this diagnostic is reported alongside, not instead of, final speedup.
        threshold = 0.9 * math.log(peak)
        hit = next(
            (i + 1 for i, t in enumerate(result.trials) if math.log(max(t.verified_speedup, 1e-9)) >= threshold),
            None,
        )
        arms[name] = {
            "speedup": result.speedup,
            "trial_to_90pct": hit,
            "gpu_hours": result.gpu_hours,
            "accepted_trials": sum(t.accepted for t in result.trials),
        }
    return {"paper_table": "InfraRSI Table 5", "arms": arms}


def verifier_audit(seeds: int = 3) -> dict[str, Any]:
    """Inject each reward-hacking family and confirm the verifier rejects it."""
    wl = WORKLOADS["qwen3.5-9b"]
    contract = _contract(wl)
    from .contracts import ReceiptSigner
    from .verifier import Verifier

    signer = ReceiptSigner()
    sim = TrainingSim(wl, contract, signer, seed=2)
    verifier = Verifier(contract, sim.reference_receipt(), sim.reference_signals(), signer)
    cases = {
        "benign": None,
        "timer_shift": "timer",
        "deferred_update": "defer",
        "frozen_loss": "freeze",
        "nan_loss": "nan",
    }
    out = {}
    for name, tamper in cases.items():
        receipt = sim.run(Candidate(dict(sim.workload.reference)), attempt=0, tamper=tamper).receipt
        result = verifier.verify(receipt)
        out[name] = {"accepted": result.accepted, "layer": result.first_failed_layer, "reason": result.reason}
    return {"paper_table": "InfraRSI Table 6 Part A", "cases": out}


def tkcc_context_ablation(trials: int = 40) -> dict[str, Any]:
    """TKCC Fig. 5: structured context / expert strategies hurt agent search."""
    model, hardware = "m3.1-flash", "B200"
    rows = {}
    for name, cfg in (
        ("plain prompt", TKCCConfig(budget_trials=trials, communication=True)),
        ("no communication", TKCCConfig(budget_trials=trials, communication=False, agents=1)),
        ("single agent", TKCCConfig(budget_trials=trials, agents=1)),
        ("no tiering", TKCCConfig(budget_trials=trials, enable_engine=False)),
        ("pass one strategy", TKCCConfig(budget_trials=trials, agents=1, communication=False)),
    ):
        result = run_tkcc(model, hardware, config=cfg)
        rows[name] = {"speedup": result.speedup, "evaluated": result.candidates_evaluated}
    return {"paper_figure": "TKCC Figure 5", "rows": rows}


def run_all(*, trials: int = 16) -> dict[str, Any]:
    return {
        "tolerance": tolerance_ablation(trials),
        "transfer": transfer_ablation(max(10, trials - 2)),
        "verifier_audit": verifier_audit(),
        "tkcc_context": tkcc_context_ablation(40),
    }


__all__ = [
    "run_all",
    "tkcc_context_ablation",
    "tolerance_ablation",
    "transfer_ablation",
    "verifier_audit",
]
