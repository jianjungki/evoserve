"""Plot measured DFlash batch policies without overlapping data labels."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(root: Path) -> int:
    with (root / "summary.csv").open(newline="", encoding="utf-8") as summary:
        rows = list(csv.DictReader(summary))
    arm_names = {"plain": "Autoregressive", "dflash4": "DFlash K=4", "dynamic": "Adaptive DFlash K4/0"}
    colors = {"plain": "#65758b", "dflash4": "#147d92", "dynamic": "#bd6b35"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for arm in ("plain", "dflash4", "dynamic"):
        series = [row for row in rows if row["arm"] == arm]
        concurrency = [int(row["concurrency"]) for row in series]
        throughput = [float(row["output_tok_s_median"]) for row in series]
        latency = [float(row["tpot_ms_median"]) for row in series]
        axes[0].plot(concurrency, throughput, marker="o", linewidth=2.1, markersize=6, label=arm_names[arm], color=colors[arm])
        axes[1].plot(concurrency, latency, marker="o", linewidth=2.1, markersize=6, label=arm_names[arm], color=colors[arm])
    for x in (1, 4, 8, 16):
        for axis, metric, precision in (
            (axes[0], "output_tok_s_median", ".0f"),
            (axes[1], "tpot_ms_median", ".1f"),
        ):
            points = sorted(
                (float(row[metric]), arm)
                for arm in ("plain", "dflash4", "dynamic")
                for row in rows
                if row["arm"] == arm and int(row["concurrency"]) == x
            )
            for label_index, (value, arm) in enumerate(points):
                axis.annotate(
                    format(value, precision),
                    (x, value),
                    xytext=(0, 8 + label_index * 13),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=colors[arm],
                )
    axes[0].set_ylabel("Median output throughput (tok/s)")
    axes[0].set_title("Throughput by client concurrency")
    axes[0].set_ylim(0, 500)
    axes[1].set_ylabel("Median TPOT (ms)")
    axes[1].set_title("Per-token decode latency")
    axes[1].set_ylim(0, 38)
    for axis in axes:
        axis.set_xlabel("Client max concurrency")
        axis.set_xticks((1, 4, 8, 16))
        axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    figure.suptitle("Qwen3.8-27B-FP8 · 2× L20 · three runs per point", fontsize=13)
    figure.text(0.5, 0.015, "4 DFlash tokens; adaptive schedule K=4 at 1–8 and K=0 at 9–16 · medians from vLLM benchmark JSON", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.06, 1, 0.93))
    figure.savefig(root / "dflash-policy.png", dpi=180, bbox_inches="tight")
    print(root / "dflash-policy.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/dflash-policy-20261209")))
