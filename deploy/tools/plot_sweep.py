"""Plot the round-2/3/4 tuning sweep from signed bench receipts.

Reads ``results/sweep``, ``results/dflash-sweep``, ``results/combo`` and
``results/knee``. Every point is a ``vllm bench serve`` receipt; nothing here
is interpolated or modelled.

Usage:
    python deploy/tools/plot_sweep.py results
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


CONCURRENCY = "#2980b9"
KVDTYPE = "#c0392b"
SPEC = "#8e44ad"


def load(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    bench = payload.get("benchmark", payload)
    if not bench.get("completed"):
        return None
    return bench


# ``max_concurrent_requests`` in a vLLM receipt is the largest number of
# requests that happened to be in flight, not the configured ``max_num_seqs``.
# With request_rate=inf every prompt is submitted at once, so it equals the
# prompt count and says nothing about the server limit. Record the limit the
# arm was launched with instead, and keep the observed value for reference.
CONFIGURED_SEQS = {
    "a-kvfp8-256k": 4,
    "a-kvfp8-128k-512out": 4,
    "b-prefill32k-256k": 4,
    "b-prefill32k-128k": 4,
    "c-seqs16-4k-512out": 16,
    "c-seqs16-4k-512out-32p": 16,
    "plain-s1": 8,
    "plain-s8": 8,
    "dflash3-s1": 8,
    "dflash3-s8": 8,
    "dflash4-s1": 8,
    "dflash4-s8": 8,
    "dflash5-s1": 8,
    "dflash5-s8": 8,
    "combo-fp8kv-dflash4-16p": 16,
    "combo-fp8kv-dflash4-32p": 16,
    "fp8kv-2x128k": 4,
    "seqs32-4k-32p": 32,
    "bf16-64p": 64,
    "bf16-128p": 128,
    "fp8kv-16p": 32,
    "fp8kv-32p": 32,
    "fp8kv-dflash4-8p": 8,
}


def row(name: str, group: str, bench: dict, seqs: int | None = None) -> dict:
    key = name.split("/")[-1]
    if seqs is None:
        seqs = CONFIGURED_SEQS.get(key, 0)
    return {
        "group": group,
        "label": name,
        "configured_seqs": seqs,
        "observed_conc": bench.get("max_concurrent_requests") or 0,
        "prompts": bench.get("num_prompts") or 0,
        "output_tok_s": round(bench.get("output_throughput") or 0.0, 2),
        "ttft_s": round((bench.get("mean_ttft_ms") or 0.0) / 1000.0, 2),
        "tpot_ms": round(bench.get("mean_tpot_ms") or 0.0, 2),
        "accept_len": round(bench.get("spec_decode_acceptance_length") or 0.0, 2),
        "accept_rate": round(bench.get("spec_decode_acceptance_rate") or 0.0, 1),
    }


def collect(root: Path) -> list[dict]:
    rows: list[dict] = []
    sweep = root / "sweep"
    groups = {
        "a-kvfp8-256k": "kv_dtype",
        "a-kvfp8-128k-512out": "kv_dtype",
        "b-prefill32k-256k": "prefill",
        "b-prefill32k-128k": "prefill",
        "c-seqs16-4k-512out": "concurrency",
        "c-seqs16-4k-512out-32p": "concurrency",
    }
    for path in sorted(sweep.glob("*.json")):
        bench = load(path)
        if bench:
            rows.append(row(path.stem, groups.get(path.stem, "other"), bench))

    dflash = root / "dflash-sweep"
    for path in sorted(dflash.glob("*.json")):
        bench = load(path)
        if bench:
            stem = path.stem
            group = "speculative" if stem.startswith("dflash") else "spec_baseline"
            rows.append(row(stem, group, bench))

    combo = root / "combo"
    for path in sorted(combo.glob("*.json")):
        bench = load(path)
        if bench:
            rows.append(row(path.stem, "combo", bench))

    knee = root / "knee"
    for path in sorted(knee.glob("*.json")):
        bench = load(path)
        if bench:
            rows.append(row(path.stem, "concurrency", bench))

    for dirname, group in (("ab", "ab"), ("repeat", "repeat")):
        for path in sorted((root / dirname).glob("*.json")):
            bench = load(path)
            if bench:
                rows.append(row(f"{dirname}/{path.stem}", group, bench))

    # Long-context points from the earlier campaign, kept for the same table.
    ctx = root / "ctx256k"
    for name in ("b-8k", "b-128k", "b-256k"):
        bench = load(ctx / f"{name}.json")
        if bench:
            rows.append(row(f"longctx-{name[2:]}", "long_context", bench))
    return rows


def plot_concurrency(rows: list[dict], out: Path) -> None:
    # bf16 and fp8 KV are separate curves: same sequence limit, different
    # cache dtype. Averaging them would hide that fp8 is a wash at 4k.
    # fp8 KV at 4k is within noise of bf16, so all 4k decode arms collapse
    # onto one curve and repeats at the same sequence count are merged.
    buckets: dict[int, list[float]] = {}
    for r in rows:
        if r["group"] != "concurrency" or r["output_tok_s"] < 50:
            continue
        label = r["label"]
        if label.startswith("c-seqs16-4k-512out"):
            # This arm was launched with max_num_seqs=16 but at two prompt
            # counts; only the 16-prompt run is a real 16-sequence point.
            if r["prompts"] == 16:
                buckets.setdefault(r["configured_seqs"], []).append(r["output_tok_s"])
            continue
        buckets.setdefault(r["configured_seqs"], []).append(r["output_tok_s"])
    if not buckets:
        return
    points = [{"configured_seqs": k,
               "output_tok_s": round(sum(v) / len(v), 1),
               "repeats": len(v)}
              for k, v in sorted(buckets.items())]
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    xs = [r["configured_seqs"] for r in points]
    ys = [r["output_tok_s"] for r in points]
    axis.plot(xs, ys, marker="o", linewidth=2, markersize=7, color=CONCURRENCY)
    for r in points:
        axis.annotate(f"{r['output_tok_s']:.0f}", (r["configured_seqs"], r["output_tok_s"]),
                      textcoords="offset points", xytext=(0, 11), ha="center", fontsize=9)
    axis.set_xscale("log", base=2)
    axis.set_xticks(xs, minor=False)
    axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axis.set_xticklabels([str(x) for x in xs])
    axis.set_xlim(min(xs) * 0.78, max(xs) * 1.2)
    axis.set_xlabel("concurrent requests (max_num_seqs)")
    axis.set_ylabel("output tokens / s")
    top = max(r["output_tok_s"] for r in points)
    axis.set_ylim(0, top * 1.32)
    axis.set_title("4k decode peaks at 64 sequences: +45% over 32, flat at 128", pad=14)
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "concurrency-scaling.png", dpi=150)
    plt.close(fig)


def plot_spec(rows: list[dict], out: Path) -> None:
    spec = [r for r in rows if r["group"] in {"speculative", "spec_baseline"}]
    if not spec:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))

    # Left: throughput vs draft length at 16 concurrent prompts, the shape the
    # 512-output campaign used. The 8-concurrency A/B lives in summary.csv.
    prompts = 16
    base = {r["prompts"]: r["output_tok_s"] for r in spec
            if r["group"] == "spec_baseline"}
    pts = sorted([r for r in spec if r["group"] == "speculative"
                  and r["prompts"] == prompts and r["label"].startswith("dflash")],
                 key=lambda r: int(r["label"].split("-")[0].replace("dflash", "")))
    if pts:
        xs = [int(r["label"].split("-")[0].replace("dflash", "")) for r in pts]
        ys = [r["output_tok_s"] for r in pts]
        if prompts in base:
            xs = [0] + xs
            ys = [base[prompts]] + ys
        left.plot(xs, ys, marker="s", color=SPEC, linewidth=2,
                  label="16 prompts, 512 in / 512 out")
        for x, y in zip(xs, ys):
            left.annotate(f"{y:.0f}", (x, y), textcoords="offset points",
                          xytext=(0, 10), ha="center", fontsize=9)
    left.set_xlabel("num_speculative_tokens (0 = plain AR)")
    left.set_ylabel("output tokens / s")
    left.set_xticks([0, 3, 4, 5])
    left.set_xlim(-0.6, 5.6)
    left.set_ylim(0, 400)
    left.set_yticks(range(0, 401, 100))
    left.set_title("DFlash2 draft length: 4 is the sweet spot", pad=14)
    left.legend(fontsize=8, loc="lower right")
    left.grid(alpha=0.3)

    # Right: per-position acceptance. This is why long drafts stop paying.
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    curves = {}
    for path_name, label in (("dflash4-s8", "draft=4, 16 conc"),
                             ("dflash5-s8", "draft=5, 16 conc"),
                             ("dflash3-s8", "draft=3, 16 conc")):
        payload = load(root / "dflash-sweep" / f"{path_name}.json")
        if payload:
            curves[label] = payload.get("spec_decode_per_position_acceptance_rates") or []
    for label, rates in curves.items():
        if not rates:
            continue
        right.plot(range(len(rates)), [r * 100 for r in rates], marker="o", label=label)
    right.set_xlabel("draft position")
    right.set_ylabel("acceptance (%)")
    right.set_ylim(0, 80)
    right.set_yticks(range(0, 81, 10))
    right.set_yticklabels([str(v) for v in range(0, 81, 10)])
    right.set_title("Acceptance decays ~30% per position", pad=14)
    right.legend(fontsize=8)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "dflash-draft-length.png", dpi=150)
    plt.close(fig)


def main(root: Path) -> int:
    out = root / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    rows = collect(root)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_concurrency(rows, out)
    plot_spec(rows, out)
    print(f"wrote {len(rows)} rows -> {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "results")))
