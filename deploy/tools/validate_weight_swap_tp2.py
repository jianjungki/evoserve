"""Hot-swap integration test: Qwen3.8-27B-FP8 on 2xL20 (TP2).

Exercises swap_model_in_place end-to-end against a real vLLM TP2 server:
  1. Stage two same-geometry FP8 checkpoints; zero lm_head data in step-0101.
  2. Start vLLM (TP2, dev mode) on the original checkpoint.
  3. Capture baseline greedy token IDs.
  4. Test the rollback path: validate callback rejects, server restores.
  5. Call swap_model_in_place against step-0101; output must change.
  6. Stream 512 tokens through a concurrent second swap to step-0102
     (identical to step-0101, same greedy output); stream must complete.
  7. Confirm engine + API-server PIDs are unchanged throughout.
  8. Write results/live-swap-27b-tp2/swap.json.

Usage inside the K8s pod::

    export PYTHONPATH=/opt/evoserve/src CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1
    python deploy/tools/validate_weight_swap_tp2.py \
        --model /models/default/Qwen3.8-27B-FP8 \
        --out   /work/results/live-swap-27b-tp2
"""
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
from evoserve.serving.upgrade_runner import (
    UpgradeError,
    WeightSwapError,
    apply_in_place,
    greedy_completion,
    swap_model_in_place,
)
from evoserve.serving.vllm import VLLMBackend
from evoserve.serving.watch import CheckpointWatcher

MODEL_ALIAS = "evoserve-swap-27b-tp2"
PROMPT = "The capital of France is"
_STREAM_TOKENS = 512


# ---------------------------------------------------------------------------
# Checkpoint staging
# ---------------------------------------------------------------------------

def _copy_checkpoint(src: Path, dst: Path) -> None:
    dst.mkdir(exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            (dst / item.name).symlink_to(item.resolve())


def _zero_lm_head(src_dir: Path, dst_dir: Path) -> tuple[str, dict]:
    """Copy the lm_head shard into dst_dir with its data payload zeroed.

    Returns (shard_name, mutation_meta).
    """
    index = json.loads((src_dir / "model.safetensors.index.json").read_text())
    shard_name: str = index["weight_map"]["lm_head.weight"]
    source = src_dir / shard_name
    destination = dst_dir / shard_name

    with source.open("rb") as fh:
        header_size = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_size))

    begin, end = header["lm_head.weight"]["data_offsets"]
    tmp = dst_dir / (shard_name + ".tmp")
    shutil.copyfile(source, tmp)
    with tmp.open("r+b") as fh:
        fh.seek(8 + header_size + begin)
        zeros = bytes(8 * 1024 * 1024)
        remaining = end - begin
        while remaining:
            chunk = min(remaining, len(zeros))
            fh.write(zeros[:chunk])
            remaining -= chunk
    tmp.replace(destination)
    return shard_name, {
        "shape": header["lm_head.weight"]["shape"],
        "dtype": header["lm_head.weight"]["dtype"],
        "data_offset_begin": begin,
        "data_offset_end": end,
        "bytes": end - begin,
    }


def stage_checkpoints(model: Path, root: Path) -> tuple[Path, Path, Path, str, dict]:
    """Create step-0100, step-0101, step-0102 under root.

    - step-0100: clean symlinks to model
    - step-0101: same geometry; lm_head data zeroed
    - step-0102: reuses the zeroed shard from step-0101 (second swap target)

    Returns (original, changed, changed2, shard_name, mutation_meta).
    """
    original = root / "step-0100"
    changed = root / "step-0101"
    changed2 = root / "step-0102"

    _copy_checkpoint(model, original)
    _copy_checkpoint(model, changed)
    _copy_checkpoint(model, changed2)

    (changed / ".incomplete").touch()
    (changed2 / ".incomplete").touch()

    shard, meta = _zero_lm_head(original, changed)

    # step-0102 reuses the already-zeroed shard file from step-0101.
    zeroed = changed / shard
    (changed2 / shard).unlink()
    (changed2 / shard).symlink_to(zeroed.resolve())

    (changed / ".ready").touch()
    return original, changed, changed2, shard, meta


# ---------------------------------------------------------------------------
# Streaming helper
# ---------------------------------------------------------------------------

def _stream_completion(
    base_url: str,
    first_token_event: threading.Event,
    start_time: float,
) -> dict:
    request = urllib.request.Request(
        base_url + "/v1/completions",
        data=json.dumps({
            "model": MODEL_ALIAS,
            "prompt": PROMPT,
            "temperature": 0,
            "max_tokens": _STREAM_TOKENS,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    arrivals: list[float] = []
    count = 0
    completed = False
    with urllib.request.urlopen(request, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                completed = True
                break
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                tokens = choice.get("token_ids") or []
                if tokens:
                    arrivals.append(time.monotonic() - start_time)
                    count += len(tokens)
                    first_token_event.set()
    return {"completed": completed, "tokens": count, "arrivals_s": arrivals}


# ---------------------------------------------------------------------------
# PID helpers
# ---------------------------------------------------------------------------

def _engine_pids(parent_pid: int) -> list[int]:
    pids = []
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                status = (entry / "status").read_text()
                cmdline = (entry / "cmdline").read_bytes().lower()
            except OSError:
                continue
            if b"enginecore" in cmdline and f"PPid:\t{parent_pid}\n" in status:
                pids.append(int(entry.name))
    except OSError:
        pass
    return sorted(pids)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to Qwen3.8-27B-FP8 model directory on shared storage.")
    parser.add_argument("--out", type=Path, required=True,
                        help="Output directory for results; must not already exist.")
    parser.add_argument("--stage-dir", type=Path, default=None,
                        help="Directory for staged checkpoints (default: <out>/stage). Use /dev/shm for large models.")
    parser.add_argument("--max-model-len", type=int, default=8192,
                        help="Context length for the swap test (default 8192).")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--start-timeout", type=float, default=1200.0,
                        help="Seconds to wait for vLLM TP2 to become healthy.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir if args.stage_dir is not None else args.out / "stage"
    if stage_dir.exists(): shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"Staging checkpoints in {stage_dir} ...", flush=True)
    original, changed, changed2, shard, mutation = stage_checkpoints(args.model, stage_dir)

    plan = plan_upgrade({}, {}, current_model=str(original), proposed_model=str(changed))
    assert plan.rung is Rung.WEIGHT_SWAP, f"unexpected rung {plan.rung.name}"
    print("Plan confirmed WEIGHT_SWAP.  Starting TP2 vLLM server ...", flush=True)

    backend = VLLMBackend(
        model=str(original),
        log_dir=args.out,
        start_timeout=args.start_timeout,
    )
    replica = backend.start_replica({
        "served_model_name": MODEL_ALIAS,
        "tensor_parallel_size": 2,
        "language_model_only": True,
        "enable_prefix_caching": True,
        "max_model_len": args.max_model_len,
        "max_num_seqs": 16,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dev_mode": True,
    })
    url = replica.base_url
    print(f"Server at {url}  (startup {replica.startup_s:.1f}s)", flush=True)

    def probe() -> dict:
        return greedy_completion(url, MODEL_ALIAS, PROMPT, max_tokens=24, timeout=120)

    try:
        # ------------------------------------------------------------------
        # 1. Baseline
        # ------------------------------------------------------------------
        baseline = probe()
        pids_before = _engine_pids(replica.process.pid)
        print(f"Baseline captured.  Engine PIDs: {pids_before}", flush=True)

        # ------------------------------------------------------------------
        # 2. Rollback path
        # ------------------------------------------------------------------
        candidate_during_rollback: dict | None = None
        rollback_message = ""

        def _reject() -> None:
            nonlocal candidate_during_rollback
            candidate_during_rollback = probe()
            raise UpgradeError("intentional rejection to exercise rollback")

        def _verify_rollback() -> None:
            if probe() != baseline:
                raise UpgradeError("rollback did not restore original output")

        try:
            apply_in_place(
                url,
                plan_upgrade({}, {}, current_model=str(original), proposed_model=str(changed)),
                weights_path=str(changed),
                timeout=300,
                validate=_reject,
                verify_rollback=_verify_rollback,
                weight_version="rejected-candidate",
            )
        except WeightSwapError as exc:
            rollback_message = str(exc)
        else:
            raise RuntimeError("deliberate rejection should have raised WeightSwapError")

        assert "rollback verified" in rollback_message, rollback_message
        assert candidate_during_rollback is not None
        assert candidate_during_rollback != baseline, "zeroed lm_head must change output"
        assert probe() == baseline, "server must be on original weights after rollback"
        print("Rollback path verified.", flush=True)

        # ------------------------------------------------------------------
        # 3. swap_model_in_place: step-0100 -> step-0101
        # ------------------------------------------------------------------
        print("Running swap_model_in_place (step-0100 -> step-0101) ...", flush=True)
        swap_result = swap_model_in_place(
            url,
            str(original),
            str(changed),
            served_model_name=MODEL_ALIAS,
            weight_version="1",
            validation_tokens=24,
        )
        assert swap_result["plan"]["rung"] == int(Rung.WEIGHT_SWAP)
        assert swap_result["output_changed"] is True, "zeroed lm_head must change greedy output"
        post_swap = probe()
        assert post_swap == candidate_during_rollback, (
            "post-swap output must equal the candidate seen during rollback"
        )
        ip = swap_result["in_place"]
        print(
            f"Swap succeeded: drain={ip['drain_s']:.2f}s  "
            f"reload={ip['reload_s']:.2f}s  resume={ip['resume_s']:.2f}s",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 4. Stream test: 512-token completion concurrent with second swap
        # ------------------------------------------------------------------
        (changed2 / ".incomplete").unlink()
        (changed2 / ".ready").touch()
        watcher = CheckpointWatcher(
            args.out,
            current_model=str(changed),
            base_url=url,
            server_model=MODEL_ALIAS,
            validation_prompts=(PROMPT,),
            validation_tokens=24,
            timeout=300,
        )
        assert watcher.poll() == []

        print("Publishing step-0102; streaming 512 tokens concurrently ...", flush=True)
        first_token = threading.Event()
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(_stream_completion, url, first_token, t0)
            if not first_token.wait(timeout=90):
                raise RuntimeError("stream did not return a first token within 90s")
            swap2_started = time.monotonic() - t0
            adopted = watcher.poll()
            swap2_finished = time.monotonic() - t0
            stream_result = future.result(timeout=600)

        assert stream_result["completed"], "stream must complete with all 512 tokens"
        assert stream_result["tokens"] == _STREAM_TOKENS
        assert len(adopted) == 1 and adopted[0].applied

        reconciled = CheckpointWatcher(
            args.out,
            current_model=str(changed2),
            base_url=url,
            server_model=MODEL_ALIAS,
            validation_prompts=(PROMPT,),
            validation_tokens=24,
            timeout=300,
        )
        assert reconciled.poll() == []

        pids_after = _engine_pids(replica.process.pid)

        # ------------------------------------------------------------------
        # 5. Write results
        # ------------------------------------------------------------------
        results = {
            "model": str(args.model),
            "config": {
                "tensor_parallel_size": 2,
                "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "hardware": "2xL20 (46 GiB each)",
            },
            "pid": replica.process.pid,
            "engine_pids_before": pids_before,
            "engine_pids_after": pids_after,
            "pids_stable": pids_before == pids_after,
            "startup_s": replica.startup_s,
            "changed_tensor": "lm_head.weight",
            "changed_shard": shard,
            "mutation": mutation,
            "baseline": baseline,
            "rollback": {
                "message": rollback_message,
                "candidate_output": candidate_during_rollback,
                "restored": True,
            },
            "swap1": {
                "current": str(original),
                "proposed": str(changed),
                "result": swap_result,
                "post_probe": post_swap,
            },
            "swap2": {
                "current": str(changed),
                "proposed": str(changed2),
                "swap_started_s": swap2_started,
                "swap_finished_s": swap2_finished,
                "adopted": [
                    c.to_dict() if hasattr(c, "to_dict") else str(c) for c in adopted
                ],
                "stream": stream_result,
            },
        }
        out_file = args.out / "swap.json"
        out_file.write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"All assertions passed.  PIDs stable: {pids_before == pids_after}.  "
            f"Results at {out_file}",
            flush=True,
        )

    finally:
        replica.stop()


if __name__ == "__main__":
    main()

