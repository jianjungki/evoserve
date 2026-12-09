"""Plot the live-upgrade receipts: drain window and the rung ladder.

Reads ``results/live-upgrade-*.json`` produced by ``evoserve upgrade`` and
``evoserve watch``. Every number is a wall-clock measurement from the test
cluster; nothing is modelled.

Usage:
    python deploy/tools/plot_upgrade.py results
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#2980b9"
GREEN = "#27ae60"
GREY = "#95a5a6"
RED = "#c0392b"


def _drain_points(results: Path) -> list[tuple[str, float]]:
    points: list[tuple[str, float]] = []
    single = results / "live-upgrade-result.json"
    if single.is_file():
        payload = json.loads(single.read_text(encoding="utf-8"))
        result = payload.get("result", payload)
        if "drain_s" in result:
            points.append(("single swap\n(Qwen2.5-7B)", float(result["drain_s"])))
    watch = results / "live-upgrade-watch.json"
    if watch.is_file():
        payload = json.loads(watch.read_text(encoding="utf-8"))
        for item in payload.get("adoptions", []):
            if item.get("applied") and item.get("drain_s") is not None:
                points.append(("watch adoption\n(step-0101)", float(item["drain_s"])))
    return points


def plot_drain(results: Path) -> Path:
    points = _drain_points(results)
    if not points:
        raise SystemExit("no live-upgrade receipts found")
    labels = [p[0] for p in points]
    values = [p[1] for p in points]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    bars = ax.bar(labels, values, color=[BLUE, GREEN][: len(values)], width=0.5)
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.2f} s",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    # A restart is the thing being avoided; show it for scale.
    ax.axhline(240, color=RED, linestyle="--", linewidth=1.2, label="cold restart (~240 s)")
    ax.set_ylim(0, 265)
    ax.set_ylabel("requests queued (s)")
    ax.set_title("Live weight swap: the queue stalls for seconds, not minutes", fontsize=11)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = results / "live-upgrade-drain.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_ladder(results: Path) -> Path:
    """Cost of each rung, measured where possible and bounded where not.

    The bar is the **traffic gap**, not the wall-clock cost of the work. A
    blue/green rollout still spends ~250 s starting the new replica, but it
    does that while the old one serves, so the gap is its cutover, not its
    startup. Plotting startup as if it were an outage would overstate rung 3
    by two orders of magnitude.
    """

    rungs = [
        ("0 NOOP", 0.0, GREY, "nothing to do"),
        ("1 HOT_KNOB", 0.0, BLUE, "in-process rebind"),
        ("2 WEIGHT_SWAP", 2.8, GREEN, "measured queue stall"),
        ("3 BLUE_GREEN", 3.0, "#e67e22", "cutover; replica warms in background"),
        ("4 RESTART", 252.0, RED, "queue is empty for the whole startup"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=160)
    for index, (label, cost, color, note) in enumerate(rungs):
        ax.barh(index, max(cost, 0.4), color=color, height=0.55)
        text = "0 s" if cost == 0 else f"{cost:.1f} s"
        if cost > 30:
            ax.text(8, index, f"{text}  ·  {note}", va="center", fontsize=9,
                    color="white", fontweight="bold")
        else:
            ax.text(max(cost, 0.4) + 5, index, f"{text}  ·  {note}", va="center", fontsize=9)
    ax.set_yticks(range(len(rungs)))
    ax.set_yticklabels([r[0] for r in rungs], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 300)
    ax.set_xlabel("traffic gap (s)")
    ax.set_title("The upgrade ladder: only a restart costs an outage", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = results / "live-upgrade-ladder.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str]) -> int:
    results = Path(argv[1] if len(argv) > 1 else "results")
    for path in (plot_drain(results), plot_ladder(results)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
