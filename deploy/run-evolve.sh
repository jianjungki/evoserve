#!/usr/bin/env bash
# One RISE campaign inside the cluster.
#
# The baseline is measured from a real `vllm serve` process; EvoServe only reads
# the JSON that `vllm bench serve --save-detailed` writes. Nothing is simulated.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/qwen35-9b}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3.5-9B}"
BUILTIN_MODEL="${BUILTIN_MODEL:-qwen3.5-9b}"
OUT="${OUT:-/work/results/evolve-001}"
KEY="${KEY:-/work/.evoserve-harness-key}"
PROMPTS="${PROMPTS:-16}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-64}"
REPEATS="${REPEATS:-2}"
GPUS="${GPUS:-1}"
HARDWARE="${HARDWARE:-L20}"
MAX_CANDIDATES="${MAX_CANDIDATES:-3}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
BASE_TP="${BASE_TP:-1}"
PROPOSALS="${PROPOSALS:-}"
# An empty EXTRA_BASELINE keeps the baseline reproducible as a plain,
# unoptimised launch; it is an operator-supplied string appended verbatim.
EXTRA_BASELINE="${EXTRA_BASELINE:-}"

mkdir -p "$OUT" /work/results/serving

base_args=()
if [ -n "$EXTRA_BASELINE" ]; then
  # shellcheck disable=SC2206
  base_args+=($EXTRA_BASELINE)
fi

echo "== baseline (real vllm serve + vllm bench serve) =="
python3 -m evoserve.serving.baseline \
  --model "$MODEL_PATH" \
  --num-prompts "$PROMPTS" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
  --knob "served_model_name=$SERVED_NAME" \
  --knob language_model_only=true \
  --knob enforce_eager=true \
  --knob "gpu_memory_utilization=$GPU_MEM_UTIL" \
  --knob "max_model_len=$MAX_MODEL_LEN" \
  --knob "max_num_seqs=$MAX_NUM_SEQS" \
  --knob "max_num_batched_tokens=$MAX_MODEL_LEN" \
  --knob "tensor_parallel_size=$BASE_TP" \
  --out "$OUT/baseline.json" \
  --key "$KEY" \
  --timeout 3600

echo "== evolve (RISE loop) =="
proposal_args=()
if [ -n "$PROPOSALS" ] && [ -f "$PROPOSALS" ]; then
  proposal_args+=(--proposals "$PROPOSALS")
fi

python3 -m evoserve.cli evolve \
  --model "$MODEL_PATH" \
  --baseline "$OUT/baseline.json" \
  --builtin-model "$BUILTIN_MODEL" \
  "${proposal_args[@]}" \
  --gpus "$GPUS" --hardware "$HARDWARE" \
  --num-prompts "$PROMPTS" --input-len "$INPUT_LEN" --output-len "$OUTPUT_LEN" \
  --repeats "$REPEATS" --final-repeats 2 \
  --max-candidates "$MAX_CANDIDATES" \
  --explores 2 \
  --experience /work/results/serving/experience.json \
  --out "$OUT" \
  --key "$KEY" \
  --min-relative-gain 0.02

echo "== receipts =="
find "$OUT" -maxdepth 2 -type f -printf '%f %s bytes\n' | sort
