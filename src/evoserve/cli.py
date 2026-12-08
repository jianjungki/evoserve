"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import run_all
from .tkcc.cost_model import HARDWARE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evoserve", description=__doc__)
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

    serve = sub.add_parser("serve", help="measure fixed candidates on a real vLLM server")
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
    serve.add_argument("--key", default=".evoserve-harness-key", help="persistent HMAC key shared by baseline and candidates")

    evolve = sub.add_parser(
        "evolve",
        help="run the RISE loop: proposals + InfraRSI learning + TKCC seeds on real vLLM",
    )
    evolve.add_argument("--model", required=True)
    evolve.add_argument("--baseline", required=True, help="signed baseline receipt JSON")
    evolve.add_argument("--proposals", type=Path, help="JSON list of external agent proposals")
    evolve.add_argument(
        "--manual-seed",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="repeatable explicit legal seed layout; used instead of TKCC's automatic starts",
    )
    evolve.add_argument(
        "--proposal-command",
        help="external agent command; receives --context PATH and prints proposal JSON",
    )
    evolve.add_argument("--model-spec-json", type=Path, help="explicit ModelSpec JSON for TKCC seeds")
    # Derived from what the model layer actually knows, so a new spec cannot be
    # offered by argparse but rejected at load time (or vice versa).
    from .serving.model_spec import BUILTIN_SERVING_SPECS
    from .tkcc.cost_model import MODELS as PAPER_MODELS

    evolve.add_argument(
        "--builtin-model",
        choices=sorted(set(PAPER_MODELS) | set(BUILTIN_SERVING_SPECS)),
        help="use a paper ModelSpec instead of --model-spec-json",
    )
    evolve.add_argument("--gpus", type=int, default=8)
    # Keep this list derived from the cost model so a new SKU cannot be
    # offered by the model layer and rejected by argparse.
    evolve.add_argument(
        "--hardware", choices=sorted(HARDWARE), default="H100"
    )
    evolve.add_argument("--num-prompts", type=int, default=128)
    evolve.add_argument("--input-len", type=int, default=1024)
    evolve.add_argument("--output-len", type=int, default=128)
    evolve.add_argument("--repeats", type=int, default=2)
    evolve.add_argument("--final-repeats", type=int, default=2)
    evolve.add_argument("--max-failure-rate", type=float, default=0.0)
    evolve.add_argument("--min-relative-gain", type=float, default=0.02)
    evolve.add_argument("--max-ttft-regression", type=float, default=0.20)
    evolve.add_argument("--max-candidates", type=int, default=8)
    evolve.add_argument(
        "--explores",
        type=int,
        default=1,
        help="number of free exploration knob edits to add when no seed is given",
    )
    evolve.add_argument("--launcher", default="vllm", help="vllm executable or 'mock'")
    evolve.add_argument("--out", default="results/evolve")
    evolve.add_argument("--experience", type=Path, help="persistent ExperienceBank JSON")
    evolve.add_argument("--key", default=".evoserve-harness-key")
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
    if args.command == "evolve":
        from .serving.model_spec import ModelSpecError, builtin_model_spec, load_model_spec
        from .serving.proposals import AgentProposal, ProposalError, load_proposals, run_proposal_command
        from .serving.evolution import EvolutionCampaignError, config_from_cli, run_evolution_campaign
        from .serving.vllm import load_signer

        try:
            proposals = load_proposals(args.proposals) if args.proposals else []
            if args.manual_seed:
                # Each --manual-seed is a separate candidate, so it gets its
                # own id. Merging them into one proposal would silently and
                # them into a layout the operator never asked for and would
                # collapse every seed into a single campaign arm.
                for item in args.manual_seed:
                    proposals.append(
                        AgentProposal(
                            proposal_id=f"manual-seed-{_seed_slug(item)}",
                            knobs=_parse_manual_seed([item]),
                            hypothesis=f"explicit operator seed: {item}",
                            source="manual",
                        )
                    )
            if args.proposal_command:
                proposals.extend(
                    run_proposal_command(
                        args.proposal_command,
                        {
                            "model": args.model,
                            "baseline": str(args.baseline),
                            "num_prompts": args.num_prompts,
                            "input_len": args.input_len,
                            "output_len": args.output_len,
                        },
                    )
                )
            if args.model_spec_json and args.builtin_model:
                parser.error("use either --model-spec-json or --builtin-model, not both")
            spec = None
            if args.model_spec_json:
                spec = load_model_spec(args.model_spec_json)
            elif args.builtin_model:
                spec = builtin_model_spec(args.builtin_model)
            config = config_from_cli(
                model=args.model,
                baseline_path=args.baseline,
                proposals=proposals,
                model_spec=spec,
                gpus=args.gpus,
                hardware=args.hardware,
                num_prompts=args.num_prompts,
                input_len=args.input_len,
                output_len=args.output_len,
                repeats=args.repeats,
                final_repeats=args.final_repeats,
                max_failure_rate=args.max_failure_rate,
                min_relative_gain=args.min_relative_gain,
                max_ttft_regression=args.max_ttft_regression,
                max_candidates=args.max_candidates,
                explores=args.explores,
                launcher=args.launcher,
                out=args.out,
                experience=args.experience,
            )
            payload = run_evolution_campaign(config, signer=load_signer(args.key))
        except (ProposalError, ModelSpecError, EvolutionCampaignError) as exc:
            parser.error(str(exc))
            return 2
        print(
            json.dumps(
                {
                    "model": payload["model"],
                    "selected": None if payload["selected"] is None else payload["selected"]["id"],
                    "promoted": payload["promoted"],
                    "reason": payload["promotion_reason"],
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
        candidates.append(_parse_manual_seed(values))
    return candidates


def _parse_manual_seed(values: list[str]) -> dict:
    merged: dict = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            merged[key] = json.loads(raw)
        except json.JSONDecodeError:
            merged[key] = raw
    return merged


def _seed_slug(item: str) -> str:
    key, _, raw = item.partition("=")
    slug = "".join(ch if ch.isalnum() else "-" for ch in f"{key}-{raw}").strip("-")
    return slug or "seed"


if __name__ == "__main__":
    raise SystemExit(main())
