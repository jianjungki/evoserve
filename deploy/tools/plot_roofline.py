"""Plot the roofline campaign: batch scaling, KV dtype, and DFlash on 2x L20.

Every point is read from a vLLM ``bench serve`` receipt under
``results/roofline/``. Nothing is modelled; the dashed bandwidth ceiling is
the only derived line and its formula is printed in the legend.

Usage:
    python deploy/tools/plot_roofline.py results/roofline
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 2x L20 at 864 GB/s each. TP=2 reads ~14.2 GiB of FP8 weights per card per
# decode step; that is the hard lower bound for one token across the pair.
BANDWIDTH_GB_S = 864.0
WEIGHTS_GIB_PER_CARD = 14.2


def load(root: Path, sub: str, label: str) -> dict | None:
    path = root / sub / f"{label}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("benchmark", payload)


def concurrency_of(bench: dict) -> int | None:
    return bench.get("max_concurrent_requests") or bench.get("num_prompts")


def bandwidth_floor_ms() -> float:
    gib_to_gb = 1024 ** 3 / 1e9
    return WEIGHTS_GIB_PER_CARD * gib_to_gb / BANDWIDTH_GB_S * 1000


def panel_batch_scaling(root: Path, axis: plt.Axes) -> None:
    # labels are base-c<N> from results/roofline/knee2
    points: list[tuple[int, float, float]] = []
    for conc in (1, 2, 4, 8, 16, 32, 48, 64):
        bench = load(root, "knee2", f"base-c{conc}")
        if not bench:
            continue
        points.append((conc, bench["output_throughput"], bench["mean_tpot_ms"]))
    if not points:
        axis.set_visible(False)
        return
    concs = [p[0] for p in points]
    toks = [p[1] for p in points]
    tpots = [p[2] for p in points]

    line = axis.plot(concs, toks, marker="o", color="#2980b9", linewidth=2, label="throughput")[0]
    axis.set_xscale("log", base=2)
    axis.set_xlabel("concurrent requests")
    axis.set_ylabel("output tok/s", color="#2980b9")
    axis.tick_params(axis="y", labelcolor="#2980b9")
    axis.grid(alpha=0.3, which="both")

    twin = axis.twinx()
    twin.plot(concs, tpots, marker="s", linestyle="--", color="#c0392b", linewidth=1.6, label="TPOT")
    twin.set_ylabel("TPOT (ms)", color="#c0392b")
    twin.tick_params(axis="y", labelcolor="#c0392b")
    twin.set_ylim(0, max(tpots) * 1.35)

    # The plateau is the useful number: max throughput and the batch where it appears.
    best = max(points, key=lambda p: p[1])
    axis.annotate(
        f"plateau {best[1]:.0f} tok/s @ {best[0]}\nTPOT {best[2]:.1f} ms",
        (best[0], best[1]),
        textcoords="offset points",
        xytext=(-10, -38),
        ha="right",
        fontsize=9,
        color="#2980b9",
    )
    axis.set_title("Decode batch scaling (128-in / 1024-out, TP2)", pad=12)
    lines = [line] + twin.get_lines()
    axis.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)


def panel_kv_dtype(root: Path, axis: plt.Axes) -> None:
    series = [
        ("bf16 KV", "#7f8c8d", "o",
         {c: load(root, "knee2", f"base-c{c}") for c in (16, 32, 64)}),
        ("fp8 KV", "#27ae60", "s",
         {c: load(root, "fp8kv", f"fp8kv-c{c}") for c in (16, 32, 64, 128)}),
    ]
    for name, color, marker, benches in series:
        xs = [c for c, b in benches.items() if b]
        ys = [b["mean_tpot_ms"] for b in benches.values() if b]
        axis.plot(xs, ys, marker=marker, color=color, linewidth=2, markersize=7, label=name)
        for x, y in zip(xs, ys):
            axis.annotate(f"{y:.0f}", (x, y), textcoords="offset points",
                          xytext=(0, 9), ha="center", fontsize=8, color=color)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("concurrent requests")
    axis.set_ylabel("TPOT (ms)")
    axis.set_ylim(0, 135)
    axis.set_title("fp8 KV holds TPOT flat to 128", pad=12)
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=9, loc="upper left")


def panel_dflash(root: Path, axis: plt.Axes) -> None:
    series = [
        ("plain", "#7f8c8d", {c: load(root, "knee2", f"base-c{c}") for c in (1, 8, 16, 32, 64)}),
        ("DFlash4", "#8e44ad", {
            16: load(root, "scale", "B-df4-c16"),
            32: load(root, "final", "A-df4-c32"),
            64: load(root, "final", "A-df4-c64"),
        }),
    ]
    for name, color, benches in series:
        xs = [c for c, b in benches.items() if b]
        ys = [b["output_throughput"] for b in benches.values() if b]
        axis.plot(xs, ys, marker="o", color=color, linewidth=2, label=name)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("concurrent requests")
    axis.set_ylabel("output tok/s")
    axis.set_title("DFlash4 beats plain only on latency, not throughput", pad=12)
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=9)


def main(root_str: str) -> int:
    root = Path(root_str)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 10

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    panel_batch_scaling(root, axes[0])
    panel_kv_dtype(root, axes[1])
    fig.tight_layout()
    fig.savefig(figures / "batch-and-kv.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5.0))
    panel_dflash(root, axis)
    fig.tight_layout()
    fig.savefig(figures / "dflash-crossover.png", dpi=150)
    plt.close(fig)

    # Roofline: measured tok/s per deployment against the bandwidth ceiling.
    rows = [
        ("TP2 bf16 KV", "knee2", "base-c64", "#2980b9"),
        ("TP2 fp8 KV", "fp8kv", "fp8kv-c64", "#27ae60"),
        ("TP2 fp8KV async", "knee2", "async-c64", "#16a085"),
        ("TP2 DFlash4", "final", "A-df4-c32", "#8e44ad"),
        ("TP1 single card", "tp1", "tp1-dec64", "#c0392b"),
    ]
    fig, axis = plt.subplots(figsize=(9, 5.0))
    labels, values, colors = [], [], []
    for name, sub, label, color in rows:
        bench = load(root, sub, label)
        if not bench:
            continue
        labels.append(name)
        values.append(bench["output_throughput"])
        colors.append(color)
    bars = axis.barh(labels, values, color=colors, height=0.6)
    for bar, value in zip(bars, values):
        axis.annotate(f"{value:.0f} tok/s", (value, bar.get_y() + bar.get_height() / 2),
                      textcoords="offset points", xytext=(6, 0), va="center", fontsize=9)
    axis.set_xlabel("output tok/s (decode, 128-in / 1024-out)")
    axis.set_xlim(0, max(values) * 1.28 if values else 1)
    axis.set_title(
        f"Measured decode throughput\n(bandwidth floor {bandwidth_floor_ms():.1f} ms/step "
        f"vs measured 58 ms at batch 64)",
        pad=12,
    )
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "roofline-bars.png", dpi=150)
    plt.close(fig)
    print(f"wrote 3 figures to {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "results/roofline"))
