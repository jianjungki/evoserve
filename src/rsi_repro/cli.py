"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import run_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-repro", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="reproduce both papers and write figures")
    run.add_argument("--out", default="results")
    run.add_argument(
        "--trials",
        type=int,
        default=20,
        help="trial budget per InfraRSI workload; runs stop early once the incumbent stalls",
    )
    run.add_argument("--tkcc-trials", type=int, default=40)

    serve = sub.add_parser("serve", help="measure a real vLLM server with an RSI campaign")
    serve.add_argument("--model", required=True)
    serve.add_argument("--baseline", required=True, help="baseline receipt JSON")
    serve.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="repeatable; value parsed as JSON when possible",
    )
    serve.add_argument("--candidate-json", type=Path, help="JSON file with a list of candidate objects")
    serve.add_argument("--num-prompts", type=int, default=128)
    serve.add_argument("--input-len", type=int, default=1024)
    serve.add_argument("--output-len", type=int, default=128)
    serve.add_argument("--repeats", type=int, default=2)
    serve.add_argument("--max-failure-rate", type=float, default=0.0)
    serve.add_argument("--launcher", default="vllm", help="vllm executable, 'omni', or 'mock'")
    serve.add_argument("--out", default="results/serving")
    serve.add_argument("--key", default=".rsi-harness-key", help="persistent HMAC key shared by baseline and candidates")
    args = parser.parse_args(argv)

    if args.command == "run":
        payload = run_all(args.out, trials=args.trials, tkcc_trials=args.tkcc_trials)
        print(json.dumps({
            "infrarsi_geomean": round(payload["infrarsi"]["geomean_speedup"], 3),
            "infrarsi_mean_mfu": round(payload["infrarsi"]["mean_mfu_to"], 2),
            "tkcc_best": round(max(r["speedup"] for r in payload["tkcc"]["runs"]), 3),
            "out": args.out,
        }, indent=2))
        return 0
    if args.command == "serve":
        from .serving.campaign import CampaignConfig, run_campaign
        from .serving.vllm import launch_prefix, load_signer

        candidates = _parse_candidates(args.candidate, args.candidate_json)
        if not candidates:
            parser.error("serve requires at least one --candidate or --candidate-json")
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        launcher = launch_prefix(args.launcher)
        config = CampaignConfig(
            model=args.model,
            baseline=baseline,
            candidates=candidates,
            num_prompts=args.num_prompts,
            input_len=args.input_len,
            output_len=args.output_len,
            repeats=args.repeats,
            max_failure_rate=args.max_failure_rate,
            launcher=launcher,
            out=Path(args.out),
        )
        payload = run_campaign(config, signer=load_signer(args.key))
        print(
            json.dumps(
                {
                    "model": payload["model"],
                    "winner": None if payload["winner"] is None else payload["winner"]["knobs"],
                    "out": payload["out"],
                },
                indent=2,
            )
        )
        return 0
    return 1


def _parse_candidates(values: list[str], path: Path | None) -> list[dict]:
    candidates: list[dict] = []
    if path is not None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise SystemExit("--candidate-json must contain a JSON list of objects")
        candidates.extend(dict(item) for item in payload)
    if values:
        merged: dict = {}
        for item in values:
            if "=" not in item:
                raise SystemExit(f"--candidate expects KEY=VALUE, got {item!r}")
            key, raw = item.split("=", 1)
            try:
                merged[key] = json.loads(raw)
            except json.JSONDecodeError:
                merged[key] = raw
        candidates.append(merged)
    return candidates


if __name__ == "__main__":
    raise SystemExit(main())
