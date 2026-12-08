"""Plot a measured evolve campaign: throughput, latency, and the Pareto front.

Every point comes from a signed ``evolve_campaign.json`` written by the in-cluster
loop (``vllm serve`` + ``vllm bench serve``). Nothing is interpolated: each arm
is plotted at the median over its repeats, and the per-request distributions come
from the raw ``itls``/``ttfts`` arrays vLLM recorded.

Usage:
    python deploy/tools/plot_campaign.py results/k8s-evolve-004/evolve_campaign.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


LABELS = {
    "batch-4": "max_num_seqs=4",
    "batch-8": "max_num_seqs=8",
    "batch-4-graph": "seqs=4 + CUDA Graph",
    "batch-4-mtp-2": "seqs=4 + MTP(2)",
    "batch-8-graph": "seqs=8 + CUDA Graph",
    "batch-8-mtp-2": "seqs=8 + MTP(2)",
}

# Compact tags for the scatter, where full knob strings collide.
SHORT = {
    "batch-4": "s4",
    "batch-8": "s8",
    "batch-4-graph": "s4+G",
    "batch-4-mtp-2": "s4+M2",
}


def short_label(row: dict) -> str:
    if row["id"] in SHORT:
        return SHORT[row["id"]]
    knobs = row["knobs"]
    text = f"s{knobs.get('max_num_seqs', 1)}"
    if knobs.get("enforce_eager") is False:
        text += "+G"
    spec = knobs.get("speculative_config") or {}
    if spec.get("method") == "mtp":
        text += f"+M{spec.get('num_speculative_tokens')}"
    return text


def label(candidate_id: str) -> str:
    return LABELS.get(candidate_id, candidate_id)


def knob_label(knobs: dict) -> str:
    """A short, deterministic name for a knob set (used when there is no id)."""

    parts = [f"seqs={knobs.get('max_num_seqs', 1)}"]
    if knobs.get("enforce_eager") is False:
        parts.append("Graph")
    spec = knobs.get("speculative_config") or {}
    if spec.get("method") == "mtp":
        parts.append(f"MTP({spec.get('num_speculative_tokens')})")
    if knobs.get("enable_prefix_caching") is False:
        parts.append("no-prefix-cache")
    return " + ".join(parts)


def normalize_candidates(payload: dict) -> list[dict]:
    """Flatten the two campaign schemas into ``{id, knobs, receipts, decision}``.

    ``evolve`` nests the candidate under ``candidate``; ``serve`` keeps the knobs
    at the top level with no id.
    """

    rows = []
    for candidate in payload.get("candidates") or ():
        if candidate.get("candidate"):
            rows.append(
                {
                    "id": candidate["candidate"]["id"],
                    "knobs": candidate["candidate"]["knobs"],
                    "receipts": candidate.get("receipts") or [],
                    "decision": candidate.get("decision") or {},
                }
            )
            continue
        knobs = candidate.get("knobs") or {}
        rows.append(
            {
                "id": knob_label(knobs),
                "knobs": knobs,
                "receipts": candidate.get("receipts") or [],
                "decision": candidate.get("decision") or {},
            }
        )
    return rows


def tpot_samples(benchmark: dict) -> list[float]:
    """Per-request mean inter-token latency in milliseconds.

    ``vllm bench serve`` stores ``itls`` in seconds while ``mean_tpot_ms`` is in
    milliseconds; converting here keeps the box plot on the same axis as TPOT.
    """

    return [
        1000.0 * float(sum(row)) / len(row)
        for row in benchmark.get("itls") or ()
        if row
    ]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def arms(payload: dict) -> list[dict]:
    """One row per distinct knob set, using the medians across its receipts."""

    rows = [
        {
            "id": "baseline",
            "label": "baseline\n(seqs=1, eager)",
            "knobs": payload["baseline"].get("knobs") or {},
            "receipts": [payload["baseline"]],
            "promoted": False,
        }
    ]
    for candidate in normalize_candidates(payload):
        receipts = candidate.get("receipts") or []
        if not receipts:
            continue
        rows.append(
            {
                "id": candidate["id"],
                "label": label(candidate["id"]),
                "knobs": candidate["knobs"],
                "receipts": receipts,
                "promoted": bool((candidate.get("decision") or {}).get("promote")),
            }
        )
    for row in rows:
        benches = [receipt["benchmark"] for receipt in row["receipts"]]
        row["tps"] = statistics.median(b["output_throughput"] for b in benches)
        row["tpot"] = statistics.median(b["mean_tpot_ms"] for b in benches)
        row["ttft"] = statistics.median(b["mean_ttft_ms"] for b in benches)
        row["tpot_p95"] = statistics.median(percentile(tpot_samples(b), 0.95) for b in benches)
        row["ttft_first"] = min(min(b["ttfts"]) for b in benches if b.get("ttfts"))
        row["samples"] = [
            sample
            for b in benches
            for sample in tpot_samples(b)
        ]
    return rows


def pareto(rows: list[dict]) -> list[dict]:
    """Arms not dominated on (throughput up, TPOT down)."""

    front = []
    for row in rows:
        dominated = any(
            other is not row
            and other["tps"] >= row["tps"]
            and other["tpot"] <= row["tpot"]
            and (other["tps"] > row["tps"] or other["tpot"] < row["tpot"])
            for other in rows
        )
        if not dominated:
            front.append(row)
    return sorted(front, key=lambda item: item["tps"])


def collect(payloads: list[dict]) -> tuple[dict, list[dict]]:
    """Merge one or more campaigns that share a frozen baseline.

    ``serve --candidate-json`` writes a second file for a follow-up round, so
    the report is assembled from all of them. Candidates are keyed by their
    knob set, and a candidate that appears twice keeps its last measurement.
    """

    baseline = payloads[0]["baseline"]
    merged: dict[str, dict] = {}
    for payload in payloads:
        for candidate in normalize_candidates(payload):
            if not candidate.get("receipts"):
                continue
            key = json.dumps(candidate["knobs"], sort_keys=True)
            merged[key] = candidate
    first = payloads[0]
    return (
        {
            **first,
            "baseline": baseline,
            "candidates": [
                {"candidate": {"id": row["id"], "knobs": row["knobs"]},
                 "knobs": row["knobs"],
                 "receipts": row["receipts"],
                 "decision": row["decision"]}
                for row in merged.values()
            ],
            # The last payload is the widest, but every payload shares the shape.
            "config": {**(first.get("config") or {}), **(payloads[-1].get("config") or {})},
        },
        payloads,
    )


def plot(payload: dict, out: Path) -> None:
    rows = arms(payload)
    baseline = rows[0]
    searched = rows[1:]
    front = pareto(rows)
    config = payload.get("config") or {}
    hardware = config.get("hardware", "?")
    model = payload.get("model_description") or Path(str(payload.get("model"))).name

    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.suptitle(
        f"EvoServe RSI campaign — {model} on 1× {hardware}\n"
        f"{config.get('num_prompts')} prompts × {config.get('input_len')} in / "
        f"{config.get('output_len')} out, real vLLM measurements",
        fontsize=11,
        fontweight="bold",
    )

    # ---------------------------------------------------- throughput vs TPOT
    ax = axes[0][0]
    # Small deterministic jitter: several arms share a TPOT to within a
    # millisecond, and identical points would otherwise hide each other.
    for index, row in enumerate(sorted(searched, key=lambda item: (item["tpot"], item["tps"]))):
        jitter = (index % 3 - 1) * 1.6
        x = row["tpot"] + jitter
        ax.scatter(
            x,
            row["tps"],
            s=90,
            zorder=3,
            color="#2b7bba" if row["promoted"] else "#9fb6c9",
            edgecolor="#1b3a54",
            linewidth=0.8,
        )
        ax.annotate(
            short_label(row),
            (x, row["tps"]),
            textcoords="offset points",
            xytext=(0, 9),
            fontsize=7.5,
            ha="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.75},
        )
    ax.scatter(
        baseline["tpot"],
        baseline["tps"],
        s=150,
        marker="X",
        color="#c0392b",
        zorder=4,
        edgecolor="black",
        linewidth=0.7,
    )
    ax.annotate(
        "baseline",
        (baseline["tpot"], baseline["tps"]),
        textcoords="offset points",
        xytext=(-10, 10),
        fontsize=7.5,
        ha="right",
    )
    ax.plot(
        [row["tpot"] for row in front],
        [row["tps"] for row in front],
        "--",
        color="#1b3a54",
        linewidth=1.0,
        alpha=0.5,
        zorder=2,
        label="Pareto front",
    )
    ax.set_xlabel("median TPOT (ms/token, lower is better)")
    ax.set_ylabel("output throughput (tok/s, higher is better)")
    ax.set_title("What each arm buys")
    ax.legend(loc="center right", frameon=False, fontsize=8)
    ax.set_xlim(0, max(row["tpot"] for row in rows) * 1.30)
    ax.set_ylim(0, max(row["tps"] for row in rows) * 1.22)
    ax.text(
        0.02,
        0.06,
        "s=seqs  G=CUDA Graph  M=MTP tokens",
        transform=ax.transAxes,
        fontsize=6.5,
        color="#555555",
    )

    # ---------------------------------------------------- throughput bars
    ax = axes[0][1]
    ordered = [baseline, *sorted(searched, key=lambda item: item["tps"])]
    colors = ["#c0392b"] + [
        "#1f6f43" if row["promoted"] else "#9fb6c9" for row in ordered[1:]
    ]
    positions = range(len(ordered))
    ax.bar(positions, [row["tps"] for row in ordered], color=colors, width=0.62)
    for index, row in enumerate(ordered):
        gain = (row["tps"] / baseline["tps"] - 1.0) if baseline["tps"] else 0.0
        text = "baseline" if index == 0 else f"+{gain:.0%}"
        ax.text(
            index,
            row["tps"] + baseline["tps"] * 0.03,
            text,
            ha="center",
            fontsize=7.5,
            fontweight="bold" if index else "normal",
        )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(
        ["baseline" if index == 0 else row["label"] for index, row in enumerate(ordered)],
        rotation=22,
        ha="right",
        fontsize=7.5,
    )
    ax.set_ylabel("output throughput (tok/s)")
    ax.set_title("Throughput gain over the frozen baseline")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))

    # ---------------------------------------------------- TTFT
    ax = axes[1][0]
    ax.bar(positions, [row["ttft"] / 1000.0 for row in ordered], color=colors, width=0.62)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(
        ["baseline" if index == 0 else row["label"] for index, row in enumerate(ordered)],
        rotation=22,
        ha="right",
        fontsize=7.5,
    )
    ax.set_ylabel("mean TTFT (s)")
    ax.set_title("Time to first token (includes queueing)")
    for index, row in enumerate(ordered):
        ax.text(
            index,
            row["ttft"] / 1000.0 + 0.6,
            f"{row['ttft'] / 1000.0:.1f}s",
            ha="center",
            fontsize=7.5,
        )

    # ---------------------------------------------------- TPOT distribution
    ax = axes[1][1]
    # The box plot is only legible with a handful of arms, so show the baseline
    # and the three configurations an operator would actually choose between:
    # best throughput, best latency, and best throughput-per-latency.
    best_tps = max(searched, key=lambda item: item["tps"])
    best_latency = min(searched, key=lambda item: item["tpot"])
    layout_only = [row for row in searched if not row["knobs"].get("speculative_config")]
    best_layout = max(layout_only, key=lambda item: item["tps"]) if layout_only else best_tps
    compare = [baseline]
    for row in (best_latency, best_layout, best_tps):
        if all(row is not other for other in compare):
            compare.append(row)
    box = ax.boxplot(
        [row["samples"] for row in compare],
        tick_labels=["baseline" if row is baseline else row["label"] for row in compare],
        patch_artist=True,
        showfliers=False,
        widths=0.55,
    )
    for patch, color in zip(box["boxes"], ["#c0392b", "#1f6f43", "#2b7bba", "#8e6bbf"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for median in box["medians"]:
        median.set_color("black")
        median.set_linewidth(1.2)
    ax.set_ylabel("per-request TPOT (ms/token)")
    ax.set_title("Decode latency distribution (all requests, all repeats)")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=7.5)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

    print(f"wrote {out}")
    print("\narm                  tps    gain   TPOT   TPOTp95  TTFT  promoted")
    for row in [baseline, *sorted(searched, key=lambda item: -item["tps"])]:
        gain = (row["tps"] / baseline["tps"] - 1.0) if baseline["tps"] else 0.0
        print(
            f"  {row['label'].splitlines()[0]:<20} {row['tps']:6.2f} {gain:+6.1%} "
            f"{row['tpot']:7.2f} {row['tpot_p95']:8.2f} {row['ttft'] / 1000:6.1f}s "
            f"{'yes' if row['promoted'] else 'no'}"
        )
    print("\nPareto front:", " -> ".join(row["label"].splitlines()[0] for row in front))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    sources = [Path(item) for item in argv[1:]]
    payloads = [json.loads(source.read_text(encoding="utf-8")) for source in sources]
    payload, _ = collect(payloads)
    plot(payload, sources[0].parent / "campaign.png")
    if len(sources) > 1:
        print(f"merged {len(sources)} campaigns: {', '.join(s.name for s in sources)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
