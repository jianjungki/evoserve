"""Command line entry point."""

from __future__ import annotations

import argparse
import json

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
