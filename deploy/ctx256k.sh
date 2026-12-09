#!/usr/bin/env bash
# 256k + multi-turn + DFlash2 campaign for Qwen3.8-27B-FP8.
#
# KV geometry (measured): 52,370 tokens in 10.13 GiB on 1x L20
#   => 203 KiB per token per card at TP1
#   => 16 full-attention layers * 4 KV heads * 256 head_dim * 2 (K,V) * 2 B
# A 256k request is ~52 GiB of KV at TP1, so TP2 (32 KiB/token/card, ~8 GiB
# for 256k) is the only layout where the native 262,144 window is admissible.
set -euo pipefail

MODEL="${MODEL:-/models/default/Qwen3.8-27B-FP8}"
PREDICTED="${PREDICTED:-false}"
DRAFT="${DRAFT:-/draft}"
OUT="${OUT:-/work/results/ctx256k}"
KEY="${KEY:-/work/.evoserve-harness-key}"
TP="${TP:-2}"
PY="${PY:-/opt/vllm/bin/python}"
VLLM_BIN="${VLLM_BIN:-/opt/vllm/bin/vllm}"
CTX="${CTX:-262144}"

mkdir -p "$OUT" /work/data

spec=()
if [ "$PREDICTED" = "true" ]; then
  spec=(--knob "speculative_config={\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7}")
fi

common=(
  --launcher "$VLLM_BIN"
  --model "$MODEL"
  --key "$KEY"
  --timeout 7200
  --knob served_model_name=Qwen/Qwen3.8-27B-FP8
  --knob language_model_only=true
  --knob enforce_eager=false
  --knob gpu_memory_utilization=0.92
  --knob "max_model_len=$CTX"
  --knob "tensor_parallel_size=$TP"
  --knob enable_prefix_caching=true
  "${spec[@]}"
)

tag="base"
if [ "$PREDICTED" = "true" ]; then tag="dflash"; fi

run_arm () {  # name prompts input output seqs batched outfile
  local name="$1" prompts="$2" input="$3" output="$4" seqs="$5" batched="$6" outfile="$7"
  echo "== [$tag] $name : $prompts x ${input}in/${output}out, seqs=$seqs =="
  $PY -m evoserve.serving.baseline \
    "${common[@]}" \
    --num-prompts "$prompts" --input-len "$input" --output-len "$output" \
    --knob "max_num_batched_tokens=$batched" \
    --knob "max_num_seqs=$seqs" \
    --out "$OUT/$outfile"
}

# --- A. decode throughput baseline at 4k (comparable to campaign #4) ---
run_arm "4k steady" 16 512 64 8 4096 "a-4k-s8.json"

# --- B. single-request long-context ladder: isolates prefill + long decode ---
run_arm "8k"   1 8192   64 1 16384 "b-8k.json"
run_arm "32k"  1 32768  64 1 16384 "b-32k.json"
run_arm "128k" 1 131072 64 1 16384 "b-128k.json"
run_arm "256k" 1 261120 64 1 16384 "b-256k.json"

# --- C. long decode at depth: 128k prompt, 512 output tokens ---
run_arm "128k/512out" 1 131072 512 1 16384 "c-128k-512out.json"

# --- D. multi-turn: concurrent conversations with a shared 32k prefix ---
# Overlapping prefixes are what real chat replay looks like: turn N+1 reuses
# turn N's KV. Prefix caching should make TTFT flat across turns.
$PY - "$OUT" <<'PY'
import json, os, sys, random
out = sys.argv[1]
random.seed(0)
def words(n, tag):
    return " ".join("%s%d" % (tag, i) for i in range(n))
rows = []
for conv in range(8):
    for turn in range(4):
        # 32k-token digest, then the conversation so far, growing per turn
        prompt = (words(4000, "doc") + "\n" + words(2000, "ctx") + "\n"
                  + " ".join("user%d: %s" % (t, words(50, "q")) for t in range(turn + 1)))
        rows.append({"prompt": prompt, "output_tokens": 128})
with open(os.path.join(out, "multiturn.jsonl"), "w") as fh:
    for row in rows:
        fh.write(json.dumps(row) + "\n")
print("wrote", len(rows), "rows")
PY

echo "== [$tag] multi-turn bench =="
$VLLM_BIN bench serve \
  --backend openai \
  --base-url "http://127.0.0.1:8000" \
  --model Qwen/Qwen3.8-27B-FP8 \
  --dataset-name custom \
  --dataset-path "$OUT/multiturn.jsonl" \
  --custom-output-len -1 \
  --save-result --save-detailed \
  --result-filename "$OUT/d-multiturn.json" || true

echo "== receipts =="
find "$OUT" -maxdepth 1 -type f -printf '%f %s\n' | sort
