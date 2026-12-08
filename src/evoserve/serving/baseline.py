"""Capture a baseline receipt from a real vLLM server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .vllm import DisplayNameServer, VLLMBackend, launch_prefix, load_signer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-prompts", type=int, default=128)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--launcher", default="vllm")
    parser.add_argument(
        "--knob",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="repeatable baseline launch knob, parsed as JSON when possible",
    )
    parser.add_argument("--out", type=Path, default=Path("results/serving/baseline.json"))
    parser.add_argument("--key", type=Path, default=Path(".evoserve-harness-key"))
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args(argv)

    signer = load_signer(args.key)
    is_mock = args.launcher == "mock"
    backend = (
        DisplayNameServer(model=args.model, log_dir=args.out.parent / "logs", signer=signer)
        if is_mock
        else VLLMBackend(
            model=args.model,
            launcher=launch_prefix(args.launcher),
            log_dir=args.out.parent / "logs",
            start_timeout=args.timeout,
            signer=signer,
        )
    )
    receipt = backend.run(
        _parse_knobs(args.knob),
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(receipt.to_json(), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "backend": receipt.receipt.get("backend")}, indent=2))
    return 0


def _parse_knobs(values: list[str]) -> dict:
    knobs: dict = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"--knob expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            knobs[key] = json.loads(raw)
        except json.JSONDecodeError:
            knobs[key] = raw
    return knobs


if __name__ == "__main__":
    raise SystemExit(main())
