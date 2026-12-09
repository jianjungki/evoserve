"""Plot the 256k / multi-turn / DFlash campaign from measured receipts.

Every number is read from ``results/ctx256k/*.json`` (signed receipts) or from
``summary.csv``, which is generated from those receipts. Nothing is modelled.

Usage:
    python deploy/tools/plot_longctx.py results/ctx256k
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_receipt(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("benchmark", payload)


def main(root: Path) -> int:
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    ladder = [("8k", "b-8k.json"), ("128k", "b-128k.json"), ("256k", "b-256k.json")]
    contexts, ttfts, tpots = [], [], []
    for label, name in ladder:
        path = root / name
        if not path.exists():
            continue
        bench = load_receipt(path)
        if not bench.get("completed"):
            continue
        contexts.append(label)
        ttfts.append(bench["mean_ttft_ms"] / 1000.0)
        tpots.append(bench["mean_tpot_ms"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    left.bar(contexts, ttfts, color="#c0392b", width=0.55)
    left.set_yscale("log")
    left.set_ylabel("TTFT (s, log scale)")
    left.set_title("Long-context prefill, TP2 (single request)", pad=14)
    # Headroom above the tallest bar so the value label never collides with
    # the title (the 256k label used to sit on top of it).
    if ttfts:
        left.set_ylim(min(ttfts) * 0.45, max(ttfts) * 3.2)
    for index, value in enumerate(ttfts):
        left.annotate(f"{value:.1f}s", (index, value), textcoords="offset points",
                      xytext=(0, 8), ha="center", fontsize=9)
    left.grid(axis="y", alpha=0.3)

    right.plot(contexts, tpots, marker="o", color="#27ae60", linewidth=2)
    right.set_ylabel("TPOT (ms)")
    right.set_ylim(0, max(tpots) * 1.4 if tpots else 1)
    right.set_xlim(-0.4, len(contexts) - 0.6)
    right.set_title("Decode cost is flat in context length", pad=14)
    for index, value in enumerate(tpots):
        right.annotate(f"{value:.1f} ms", (index, value), textcoords="offset points",
                       xytext=(0, 10), ha="center", fontsize=9)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "longctx-ladder.png", dpi=150)
    plt.close(fig)

    turn_files = sorted(root.glob("chat-*.json"))
    if turn_files:
        fig, axis = plt.subplots(figsize=(9, 4.6))
        plotted: list[float] = []
        # Round 0 series sit within a few percent of each other, and after the
        # cache warms up the tail values converge again, so labels are pulled
        # apart horizontally per series instead of only vertically.
        offsets = [(-13, -14), (0, 9), (13, 11)]
        stagger = [10, -16, 26]
        for series, path in enumerate(turn_files):
            report = json.loads(path.read_text(encoding="utf-8"))
            by_round = report.get("ttft_by_round_s") or {}
            if not by_round:
                continue
            rounds = sorted(by_round, key=int)
            values = [by_round[r] for r in rounds]
            line, = axis.plot(rounds, values, marker="o", label=path.stem)
            plotted.extend(values)
            dx, dy = offsets[series % len(offsets)]
            for index, (round_no, value) in enumerate(zip(rounds, values)):
                if index == 0:
                    dx0, dy0 = 0, stagger[series % len(stagger)]
                else:
                    dx0, dy0 = dx, dy
                axis.annotate(f"{value:.2f}s" if value < 10 else f"{value:.1f}s",
                              (round_no, value), textcoords="offset points",
                              xytext=(dx0, dy0), ha="center", fontsize=7,
                              color=line.get_color())
        axis.set_yscale("log")
        axis.set_xlabel("conversation round")
        axis.set_ylabel("per-turn TTFT (s, log scale)")
        axis.set_title("Multi-turn chat: prefix cache collapses TTFT after round 0",
                       pad=14)
        axis.set_xlim(-0.3, 3.45)
        if plotted:
            axis.set_ylim(min(plotted) * 0.55, max(plotted) * 2.6)
        axis.grid(alpha=0.3, which="both")
        axis.legend(fontsize=8, loc="upper right", framealpha=0.9)
        fig.tight_layout()
        fig.savefig(figures / "multiturn-ttft.png", dpi=150)
        plt.close(fig)

    summary = root / "summary.csv"
    if summary.exists():
        rows = list(csv.DictReader(summary.open(encoding="utf-8")))
        bars = [r for r in rows if r["group"] in {"single", "tp2_4k", "speculative"}]
        # Two-line labels with an explicit short tag: the full label wrapped at
        # every comma produced overlapping text in the previous version.
        short = {
            "single L20, seqs=1 eager (frozen baseline)": "1x L20  s1 eager",
            "single L20, seqs=4 eager": "1x L20  s4 eager",
            "single L20, seqs=8 eager": "1x L20  s8 eager",
            "single L20, seqs=8 CUDA Graph": "1x L20  s8 + graph",
            "single L20, seqs=8 Graph+MTP(2)": "1x L20  s8 + graph + MTP2",
            "TP2, 4k ctx, seqs=8, 64 out": "2x L20  s8  64 out",
            "TP2, 4k ctx, seqs=8, 512 out": "2x L20  s8  512 out",
            "TP2, 4k ctx, seqs=1, 512 out": "2x L20  s1  512 out",
            "TP2 + DFlash2, seqs=8, 512 out": "2x L20  s8  512 out + DFlash2",
            "TP2 + DFlash2, seqs=1, 512 out": "2x L20  s1  512 out + DFlash2",
        }
        labels = [short.get(r["label"], r["label"]) for r in bars]
        values = [float(r["output_tok_s"]) for r in bars]
        colors = {"single": "#7f8c8d", "tp2_4k": "#2980b9", "speculative": "#8e44ad"}
        fig, axis = plt.subplots(figsize=(10.5, 0.52 * len(bars) + 1.9))
        positions = range(len(bars))
        axis.barh(positions, values, color=[colors[r["group"]] for r in bars], height=0.68)
        axis.set_yticks(list(positions))
        axis.set_yticklabels(labels, fontsize=9)
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.16)
        axis.set_xlabel("output tokens / s")
        axis.set_title("Throughput: single card -> TP2 -> TP2 + DFlash2")
        for index, value in enumerate(values):
            axis.text(value + max(values) * 0.012, index, f"{value:.0f}",
                      va="center", fontsize=9)
        axis.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures / "throughput-bars.png", dpi=150)
        plt.close(fig)

    print("wrote", ", ".join(p.name for p in sorted(figures.iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/ctx256k")))
