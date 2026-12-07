"""End-to-end reproduction experiments and figure generation."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

from .contracts import ReceiptSigner, TaskContract
from .infrarsi.experience import ExperienceBank, seed_bank_from_table
from .infrarsi.search import SearchConfig, run_campaign
from .infrarsi.sim import WORKLOADS, TrainingSim
from .tkcc.cost_model import HARDWARE, MODELS, CostModel, TrainingShape
from .tkcc.loop import TKCCConfig, run_tkcc
from .verifier import Verifier


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results"


def contract_for(workload) -> TaskContract:
    return TaskContract(
        task_id=f"repro-{workload.model}",
        workload=workload.name,
        model=workload.model,
        hardware=workload.hardware,
        nodes=workload.nodes,
        gpus_per_node=workload.gpus,
        tokens_per_update=1_048_576,
        seq_len=4096,
        precision_menu=("bf16",),
        loss_relative_tolerance=0.03,
        eval_window=(11, 30),
        memory_cap_gib=workload.memory_cap_gib,
        noise_floor=0.0004,
    )


def run_infrarsi(
    *,
    trials: int = 16,
    seeds: Iterable[int] = (7, 11, 23),
    retrieval: str = "cross_sku",
    early_stop_after: int = 0,
) -> dict[str, Any]:
    bank = seed_bank_from_table()
    per_workload: dict[str, Any] = {}
    for key, workload in WORKLOADS.items():
        contract = contract_for(workload)
        runs = []
        for seed in seeds:
            config = SearchConfig(
                budget_trials=trials,
                budgets_gpu_hours=12.0,
                seed=seed,
                experience_retrieval=retrieval,
                early_stop_after=early_stop_after,
            )
            result = run_campaign(workload, contract, seed=seed, config=config, bank=bank)
            runs.append(result.to_dict())
        speedups = [r["speedup"] for r in runs]
        per_workload[key] = {
            "name": workload.name,
            "hardware": workload.hardware,
            "baseline_mfu": workload.base_mfu,
            "runs": runs,
            "speedup_mean": statistics.fmean(speedups),
            "speedup_sd": statistics.pstdev(speedups),
            "best": max(runs, key=lambda r: r["speedup"]),
        }
    geomean = math.exp(statistics.fmean(math.log(v["speedup_mean"]) for v in per_workload.values()))
    mean_mfu = statistics.fmean(run["mfu_to"] for v in per_workload.values() for run in v["runs"])
    return {
        "paper": "InfraRSI arXiv:2611.11558",
        "trials": trials,
        "seeds": list(seeds),
        "retrieval": retrieval,
        "workloads": per_workload,
        "geomean_speedup": geomean,
        "mean_mfu_to": mean_mfu,
        "paper_geomean_speedup": 1.83,
        "paper_mean_mfu_to": 30.0,
    }


BASELINES = {
    "OptiCo": 1.23,
    "Auto-Research": 1.34,
    "RE-Bench": 1.37,
}


def run_tkcc_suite(*, trials: int = 40) -> dict[str, Any]:
    configs = [
        ("llama-1b", "H100", 32768, 1024),
        ("llama-1b", "B200", 32768, 1024),
        ("m3.1-flash", "B200", 4096, 512),
        ("deepseek-v4.1-flash", "GB300", 4096, 512),
        ("glm-5.3", "B200", 8192, 512),
        ("kimi-k3", "B200", 8192, 512),
    ]
    results = []
    for model, hardware, isl, osl in configs:
        result = run_tkcc(model, hardware, isl=isl, osl=osl, config=TKCCConfig(budget_trials=trials))
        results.append(result.to_dict())
    return {
        "paper": "TKCC arXiv:2611.14681",
        "trials": trials,
        "runs": results,
        "paper_llama_speedup": 1.7,
        "paper_frontier_speedup": 2.6,
    }


def run_cost_model_study() -> dict[str, Any]:
    out = {}
    for model_name in ("glm-5.3", "kimi-k3", "m3.1-flash", "deepseek-v4.1-flash"):
        model = MODELS[model_name]
        for hw_name in ("H100", "B200", "GB300"):
            shape = TrainingShape(batch=1, isl=4096, osl=512)
            cost = CostModel(model, HARDWARE[hw_name], shape)
            ranked = cost.rank(5)
            out[f"{model_name}@{hw_name}"] = [r.to_dict() for r in ranked]
    return out


def _plot_infrarsi(payload: dict[str, Any], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    keys = list(payload["workloads"])
    names = [payload["workloads"][k]["name"] for k in keys]
    vals = [payload["workloads"][k]["speedup_mean"] for k in keys]
    errs = [payload["workloads"][k]["speedup_sd"] for k in keys]
    mfus = [
        statistics.fmean(run["mfu_to"] for run in payload["workloads"][k]["runs"]) for k in keys
    ]
    ax = axes[0]
    bars = ax.bar(range(len(keys)), vals, yerr=errs, capsize=3, color="#2f6fdd")
    ax.set_xticks(range(len(keys)), [n.replace(" MoE", "\nMoE") for n in names], fontsize=8)
    ax.set_ylabel("Speedup vs. reference (x)")
    ax.axhline(payload["geomean_speedup"], ls="--", color="#c33", label=f"geomean {payload['geomean_speedup']:.2f}x")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}x", ha="center", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("InfraRSI: reproduced final speedup")
    ax = axes[1]
    base = [payload["workloads"][k]["baseline_mfu"] for k in keys]
    x = range(len(keys))
    ax.bar([i - 0.2 for i in x], base, width=0.4, label="baseline", color="#bbb")
    ax.bar([i + 0.2 for i in x], mfus, width=0.4, label="reproduced", color="#2f6fdd")
    ax.set_xticks(list(x), [n.replace(" MoE", "\nMoE") for n in names], fontsize=8)
    ax.set_ylabel("MFU (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Training MFU")
    fig.tight_layout()
    fig.savefig(out_dir / "infrarsi_speedup_mfu.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for key in keys:
        runs = payload["workloads"][key]["runs"]
        length = max(len(run["trials"]) for run in runs)
        curve = []
        for i in range(length):
            curve.append(
                statistics.fmean(
                    max((t["verified_speedup"] for t in run["trials"][: i + 1]), default=1.0)
                    for run in runs
                )
            )
        steps = range(1, length + 1)
        ax.plot(steps, curve, marker="o", ms=3, label=payload["workloads"][key]["name"])
    ax.axhline(1.83, ls="--", color="#333", lw=1, label="paper geomean 1.83x")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best verified speedup (x)")
    ax.set_title("Anytime search trajectory")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "infrarsi_trajectory.png", dpi=180)
    plt.close(fig)


def _plot_tkcc(payload: dict[str, Any], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = payload["runs"]
    labels = [f"{r['model']}\n{r['hardware']}" for r in runs]
    vals = [r["speedup"] for r in runs]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(range(len(runs)), vals, color="#0f8b6c")
    ax.set_xticks(range(len(runs)), labels, fontsize=7)
    ax.set_ylabel("TPS speedup vs. stock (x)")
    ax.axhline(payload["paper_llama_speedup"], ls="--", color="#c33", lw=1, label="paper Llama 1.7x")
    ax.axhline(payload["paper_frontier_speedup"], ls=":", color="#333", lw=1, label="paper frontier 2.6x")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}x", ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("TKCC: reproduced speedup over stock engine")
    fig.tight_layout()
    fig.savefig(out_dir / "tkcc_speedup.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    run = next(r for r in runs if r["model"].startswith("Llama"))
    best = 1.0
    curve = []
    for step in run["steps"]:
        ratio = step["tps"] / max(run["stock_tps"], 1e-9)
        best = max(best, ratio)
        curve.append(best)
    ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=3, color="#0f8b6c")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best TPS / stock")
    ax.set_title(f"TKCC continual loop on {run['model']} ({run['hardware']}, {run['config']})")
    fig.tight_layout()
    fig.savefig(out_dir / "tkcc_trajectory.png", dpi=180)
    plt.close(fig)


def run_all(out_dir: str | Path | None = None, *, trials: int = 16, tkcc_trials: int = 40) -> dict[str, Any]:
    out = Path(out_dir) if out_dir else DEFAULT_RESULTS
    out.mkdir(parents=True, exist_ok=True)
    infrarsi = run_infrarsi(trials=trials, early_stop_after=trials)
    tkcc = run_tkcc_suite(trials=tkcc_trials)
    cost = run_cost_model_study()
    (out / "infrarsi.json").write_text(json.dumps(infrarsi, indent=2), encoding="utf-8")
    (out / "tkcc.json").write_text(json.dumps(tkcc, indent=2), encoding="utf-8")
    (out / "cost_model.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    _plot_infrarsi(infrarsi, out)
    _plot_tkcc(tkcc, out)
    _plot_summary(infrarsi, tkcc, out)
    return {"infrarsi": infrarsi, "tkcc": tkcc, "cost_model": cost}


def _plot_summary(infrarsi: dict[str, Any], tkcc: dict[str, Any], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.45, wspace=0.3)

    ax = fig.add_subplot(gs[0, :2])
    keys = list(infrarsi["workloads"])
    names = [infrarsi["workloads"][k]["name"].replace(" MoE", "\nMoE") for k in keys]
    paper = [1.73, 2.75, 1.55, 1.51]
    ours = [infrarsi["workloads"][k]["speedup_mean"] for k in keys]
    x = range(len(keys))
    ax.bar([i - 0.2 for i in x], paper, width=0.38, label="paper", color="#c9d6e8")
    ax.bar([i + 0.2 for i in x], ours, width=0.38, label="reproduced", color="#2f6fdd")
    ax.set_xticks(list(x), names, fontsize=8)
    ax.set_ylabel("Speedup (x)")
    ax.set_title("InfraRSI: paper vs. reproduction")
    ax.legend(frameon=False, fontsize=8)
    for i, v in zip(x, ours):
        ax.text(i + 0.2, v + 0.04, f"{v:.2f}x", ha="center", fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    base = [infrarsi["workloads"][k]["baseline_mfu"] for k in keys]
    got = [
        statistics.fmean(run["mfu_to"] for run in infrarsi["workloads"][k]["runs"])
        for k in keys
    ]
    ax.plot([0, 50], [0, 50], ls=":", color="#999", lw=1)
    ax.scatter(base, got, s=36, color="#2f6fdd", zorder=3)
    offsets = [(12, -6), (12, -20), (-64, 4), (-58, 10)]
    for (b, g, name), (dx, dy) in zip(zip(base, got, names), offsets):
        short = name.split(chr(10))[0].split("-")[0]
        ax.annotate(
            f"{short} {b:.0f}→{g:.0f}",
            (b, g),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7,
        )
    ax.set_xlabel("baseline MFU (%)")
    ax.set_ylabel("optimized MFU (%)")
    ax.set_title("MFU lift")

    ax = fig.add_subplot(gs[1, 0])
    run = next(r for r in tkcc["runs"] if r["model"].startswith("Llama"))
    best, curve = 1.0, []
    for step in run["steps"]:
        best = max(best, step["tps"] / max(run["stock_tps"], 1e-9))
        curve.append(best)
    ax.plot(range(1, len(curve) + 1), curve, color="#0f8b6c", marker="o", ms=2)
    ax.axhline(1.7, ls="--", color="#c33", lw=1)
    ax.set_title("TKCC Llama-1B @ H100")
    ax.set_xlabel("candidate")
    ax.set_ylabel("TPS / stock")

    ax = fig.add_subplot(gs[1, 1])
    labels = ["cold", "all exp.", "cross-SKU"]
    values = [1.0, 1.0, 1.0]
    ablation_path = out_dir / "ablations.json"
    if ablation_path.exists():
        try:
            arms = json.loads(ablation_path.read_text(encoding="utf-8"))["transfer"]["arms"]
            values = [arms[name]["speedup"] for name in ("cold start", "all experience", "cross-SKU")]
        except (KeyError, ValueError, TypeError):
            pass
    ax.bar(labels, values, color=["#bbb", "#9ab", "#2f6fdd"])
    ax.set_ylim(1.0, max(values) * 1.12)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.2f}x", ha="center", fontsize=8)
    ax.set_title("Experience transfer")
    ax.set_ylabel("final speedup (x)")

    ax = fig.add_subplot(gs[1, 2])
    layers = ["L1 exec", "L2 work", "L3 opt", "L4 num", "L5 time"]
    counts = [0, 0, 0, 0, 0]
    if ablation_path.exists():
        try:
            cases = json.loads(ablation_path.read_text(encoding="utf-8"))["verifier_audit"]["cases"]
            for case in cases.values():
                if not case["accepted"] and case["layer"]:
                    counts[case["layer"] - 1] += 1
        except (KeyError, ValueError, TypeError):
            pass
    ax.bar(layers, counts, color="#444")
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("Hacks caught by layer")
    ax.set_ylabel("cases")
    fig.suptitle("Verified-search reproduction: InfraRSI (2611.11558) + TKCC (2611.14681)", fontsize=12)
    fig.savefig(out_dir / "summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


__all__ = ["BASELINES", "contract_for", "run_all", "run_cost_model_study", "run_infrarsi", "run_tkcc_suite"]
