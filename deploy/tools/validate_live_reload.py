"""Exercise changed weights, rollback, watch adoption and streaming on a test replica."""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evoserve.serving.upgrade import Rung, plan_upgrade
from evoserve.serving.upgrade_runner import UpgradeError, apply_in_place, greedy_completion
from evoserve.serving.vllm import VLLMBackend
from evoserve.serving.watch import CheckpointWatcher


MODEL_ALIAS = "evoserve-reload-smoke"
PROMPT = "The capital of France is"


def stage_checkpoints(model: Path, root: Path) -> tuple[Path, Path, str]:
    original = root / "step-0100"
    changed = root / "step-0101"
    original.mkdir()
    changed.mkdir()
    (changed / ".incomplete").touch()
    for source in model.iterdir():
        if source.is_file():
            (original / source.name).symlink_to(source.resolve())
            (changed / source.name).symlink_to(source.resolve())
    index = json.loads((original / "model.safetensors.index.json").read_text())
    source = original / index["weight_map"]["lm_head.weight"]
    target = changed / source.name
    staged = changed / "head-update.tmp"
    with source.open("rb") as source_file:
        header_size = int.from_bytes(source_file.read(8), "little")
        header = json.loads(source_file.read(header_size))
    begin, end = header["lm_head.weight"]["data_offsets"]
    shutil.copyfile(source, staged)
    with staged.open("r+b") as staged_file:
        staged_file.seek(8 + header_size + begin)
        zeros = bytes(8 * 1024 * 1024)
        remaining = end - begin
        while remaining:
            chunk = min(remaining, len(zeros))
            staged_file.write(zeros[:chunk])
            remaining -= chunk
    staged.replace(target)
    (changed / ".ready").touch()
    return original, changed, source.name


def stream(url: str, first_token: threading.Event, started: float) -> dict:
    request = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps({
            "model": MODEL_ALIAS,
            "prompt": PROMPT,
            "temperature": 0,
            "max_tokens": 512,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    arrivals: list[float] = []
    completed = False
    count = 0
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                completed = True
                break
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                tokens = choice.get("token_ids") or []
                if tokens:
                    arrivals.append(time.monotonic() - started)
                    count += len(tokens)
                    first_token.set()
    return {"completed": completed, "tokens": count, "arrivals_s": arrivals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original, changed, shard = stage_checkpoints(args.model, args.out)
    assert plan_upgrade({}, {}, current_model=str(original), proposed_model=str(changed)).rung is Rung.WEIGHT_SWAP
    print("Staged a changed lm_head.weight. Starting the 9B server.", flush=True)
    backend = VLLMBackend(model=str(original), log_dir=args.out, start_timeout=900)
    replica = backend.start_replica({
        "served_model_name": MODEL_ALIAS,
        "language_model_only": True,
        "enable_prefix_caching": True,
        "max_model_len": 8192,
        "max_num_seqs": 8,
        "gpu_memory_utilization": 0.80,
        "dev_mode": True,
    })
    url = replica.base_url

    def probe() -> dict:
        return greedy_completion(url, MODEL_ALIAS, PROMPT, max_tokens=16, timeout=120)

    def watcher() -> CheckpointWatcher:
        return CheckpointWatcher(
            args.out, current_model=str(original), base_url=url, server_model=MODEL_ALIAS,
            validation_prompts=(PROMPT,), validation_tokens=16, timeout=300,
        )

    def engine_pids() -> list[int]:
        return sorted(
            int(entry.name) for entry in Path("/proc").iterdir()
            if entry.name.isdecimal() and _is_child_engine(entry, replica.process.pid)
        )

    try:
        baseline = probe()
        initial_engine_pids = engine_pids()
        print("Original output captured. Verifying rollback after a rejected candidate.", flush=True)
        candidate_during_rollback = None

        def reject_candidate() -> None:
            nonlocal candidate_during_rollback
            candidate_during_rollback = probe()
            raise UpgradeError("intentional rejection after candidate generation")

        def verify_rollback() -> None:
            if probe() != baseline:
                raise UpgradeError("restored output differs from the original")

        try:
            apply_in_place(
                url, plan_upgrade({}, {}, current_model=str(original), proposed_model=str(changed)),
                weights_path=str(changed), timeout=300, validate=reject_candidate,
                verify_rollback=verify_rollback, weight_version="rejected-candidate",
            )
        except UpgradeError as exc:
            rollback = str(exc)
        else:
            raise RuntimeError("deliberate rejection unexpectedly applied")
        assert "rollback verified" in rollback and candidate_during_rollback != baseline
        assert candidate_during_rollback is not None and probe() == baseline

        controller = watcher()
        assert controller.poll() == []
        (changed / ".incomplete").unlink()
        assert controller.poll() == []
        print("Publishing step-0101 during a streamed completion.", flush=True)
        first_token = threading.Event()
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = pool.submit(stream, url, first_token, started)
            if not first_token.wait(timeout=90):
                raise RuntimeError("stream did not return a first token")
            swap_started = time.monotonic() - started
            adopted = controller.poll()
            swap_finished = time.monotonic() - started
            streaming = active.result(timeout=360)
        observed = probe()
        restarted = watcher()
        assert restarted.poll() == [] and restarted.current_model == str(changed)
        assert len(adopted) == 1 and adopted[0].applied
        assert observed == candidate_during_rollback and observed != baseline
        assert streaming["completed"] and streaming["tokens"] == 512
        final_engine_pids = engine_pids()
        assert initial_engine_pids and initial_engine_pids == final_engine_pids
        assert replica.process.poll() is None
        results = {
            "model": str(args.model),
            "pid": replica.process.pid,
            "engine_pids_before": initial_engine_pids,
            "engine_pids_after": final_engine_pids,
            "startup_s": replica.startup_s,
            "changed_tensor": "lm_head.weight",
            "changed_shard": shard,
            "mutation": {
                "strategy": "zero the complete stored tensor without altering the safetensors header or config",
                "tensor_data_offset": begin,
                "tensor_data_bytes": end - begin,
                "tensor_shape": header["lm_head.weight"]["shape"],
                "fixture_scope": "only the test replica; the shared model PVC stays read-only",
            },
            "before": baseline,
            "after": observed,
            "rollback": rollback,
            "watch": controller.to_dict(),
            "restart_reconciled": restarted.current_model == str(changed),
            "swap_started_s": swap_started,
            "swap_finished_s": swap_finished,
            "stream": streaming,
        }
        (args.out / "reload.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"Reload and rollback verified. Results at {args.out / 'reload.json'}", flush=True)
    finally:
        replica.stop()


def _is_child_engine(entry: Path, parent: int) -> bool:
    try:
        status = (entry / "status").read_text()
        command = (entry / "cmdline").read_bytes().lower()
        return b"enginecore" in command and f"PPid:\t{parent}\n" in status
    except (OSError, UnicodeError):
        return False


if __name__ == "__main__":
    main()
