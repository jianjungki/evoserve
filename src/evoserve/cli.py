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
    serve.add_argument("--skip-token-equivalence", dest="token_equivalence", action="store_false", default=True, help="skip exact greedy token-ID parity checks for speculative candidates")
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
    evolve.add_argument(
        "--auto-detect-model",
        type=Path,
        metavar="MODEL_DIR",
        help="auto-detect ModelSpec from config.json in a local HuggingFace model directory",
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
        "--max-tpot-ms",
        type=float,
        default=None,
        metavar="MS",
        help=(
            "hard TPOT SLO in ms; a candidate whose median TPOT exceeds this is never "
            "promoted even if it beats baseline throughput (goodput guard). "
            "Example: --max-tpot-ms 50 rejects seqs=64/TPOT=58ms for latency-sensitive use."
        ),
    )
    evolve.add_argument("--skip-token-equivalence", dest="token_equivalence", action="store_false", default=True, help="skip exact greedy token-ID parity checks for speculative candidates and final retest")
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

    upgrade = sub.add_parser(
        "upgrade",
        help="plan or apply a live model/config change without a full restart",
    )
    upgrade.add_argument("--current-knobs", type=Path, help="JSON of the running configuration")
    upgrade.add_argument("--proposed-knobs", type=Path, help="JSON of the target configuration")
    upgrade.add_argument("--current-model", help="checkpoint currently loaded")
    upgrade.add_argument("--proposed-model", help="checkpoint to load")
    upgrade.add_argument("--server", help="base URL of the live vllm serve endpoint")
    upgrade.add_argument("--served-model-name", help="model alias for pre/post reload generation probes")
    upgrade.add_argument("--weights-path", help="checkpoint directory for an in-place reload")
    upgrade.add_argument("--weight-version", help="version tag to confirm after the reload")
    upgrade.add_argument(
        "--in-process",
        action="store_true",
        help="the engine object is owned in-process, so scheduler knobs can be rebound",
    )
    upgrade.add_argument(
        "--apply",
        action="store_true",
        help="execute the plan; without this the command is a dry run",
    )
    upgrade.add_argument("--timeout", type=float, default=600.0)
    upgrade.add_argument("--out", help="write the plan/result JSON here")

    watch = sub.add_parser(
        "watch",
        help="poll for new checkpoints and reload them into a live server",
    )
    watch.add_argument("--checkpoints", type=Path, required=True)
    watch.add_argument("--current-model", required=True)
    watch.add_argument("--server", required=True)
    watch.add_argument("--served-model-name", required=True)
    watch.add_argument("--poll", type=float, default=30.0)
    watch.add_argument("--settle-polls", type=int, default=1)
    watch.add_argument("--timeout", type=float, default=1800.0)
    watch.add_argument("--validation-prompts", type=Path, help="JSON list of fixed greedy-decoding prompts")
    watch.add_argument("--validation-tokens", type=int, default=32)
    watch.add_argument("--max-polls", type=int)
    watch.add_argument("--out", help="write the adoption log here")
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
            token_equivalence=args.token_equivalence,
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
        from .serving.model_spec import ModelSpecError, builtin_model_spec, detect_model_spec, load_model_spec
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
            exclusive = sum([bool(args.model_spec_json), bool(args.builtin_model), bool(args.auto_detect_model)])
            if exclusive > 1:
                parser.error("use at most one of --model-spec-json, --builtin-model, --auto-detect-model")
            spec = None
            if args.model_spec_json:
                spec = load_model_spec(args.model_spec_json)
            elif args.builtin_model:
                spec = builtin_model_spec(args.builtin_model)
            elif args.auto_detect_model:
                spec = detect_model_spec(args.auto_detect_model)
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
                max_tpot_ms=args.max_tpot_ms,
                explores=args.explores,
                launcher=args.launcher,
                out=args.out,
                experience=args.experience,
                token_equivalence=args.token_equivalence,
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
    if args.command == "upgrade":
        from .serving.upgrade import Rung, plan_upgrade
        from .serving.upgrade_runner import UpgradeError, apply_in_place, greedy_completion

        current = _read_knobs(args.current_knobs)
        proposed = _read_knobs(args.proposed_knobs)
        plan = plan_upgrade(
            current,
            proposed,
            current_model=args.current_model,
            proposed_model=args.proposed_model,
            remote=not args.in_process,
        )
        payload: dict = {"plan": plan.to_dict(), "applied": False}
        if args.apply:
            try:
                if plan.rung is Rung.WEIGHT_SWAP:
                    if not args.server:
                        parser.error("--server is required to apply a weight swap")
                    model = args.served_model_name or current.get("served_model_name") or plan.current_model

                    def probe() -> dict:
                        return greedy_completion(args.server, model, "The capital of France is", timeout=args.timeout)

                    reference = probe()

                    def verify_rollback() -> None:
                        if reference != probe():
                            raise UpgradeError("restored output differs from the pre-reload probe")

                    result = apply_in_place(
                        args.server,
                        plan,
                        weights_path=args.weights_path or plan.proposed_model,
                        weight_version=args.weight_version,
                        timeout=args.timeout,
                        validate=probe,
                        verify_rollback=verify_rollback,
                    )
                    payload |= {"applied": True, "result": result.to_dict()}
                elif plan.rung is Rung.BLUE_GREEN:
                    raise UpgradeError("switch requires a persistent router or Kubernetes rollout")
                elif plan.rung is Rung.NOOP:
                    payload["reason"] = plan.reason
                else:
                    raise UpgradeError("this action requires an engine integration")
            except UpgradeError as exc:
                payload["error"] = str(exc)
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 2 if "error" in payload else 0
    if args.command == "watch":
        from .serving.upgrade_runner import UpgradeError
        from .serving.watch import CheckpointWatcher, WatchError

        prompts = None
        if args.validation_prompts:
            prompts = json.loads(args.validation_prompts.read_text(encoding="utf-8"))
            if not isinstance(prompts, list) or not prompts or not all(isinstance(item, str) and item for item in prompts):
                parser.error("--validation-prompts must contain a nonempty JSON list of nonempty strings")
        watcher = CheckpointWatcher(
            args.checkpoints,
            current_model=args.current_model,
            base_url=args.server,
            server_model=args.served_model_name,
            poll_s=args.poll,
            settle_polls=args.settle_polls,
            timeout=args.timeout,
            validation_prompts=tuple(prompts) if prompts is not None else None,
            validation_tokens=args.validation_tokens,
        )
        error = None
        try:
            watcher.run(max_polls=args.max_polls)
        except KeyboardInterrupt:
            pass
        except (WatchError, UpgradeError, OSError) as exc:
            error = str(exc)
        result = watcher.to_dict()
        if error is not None:
            result["error"] = error
        text = json.dumps(result, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 2 if error is not None else 0
    return 1


def _read_knobs(path: Path | None) -> dict:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(payload.get("knobs", payload))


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
