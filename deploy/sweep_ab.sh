#!/usr/bin/env bash
# Strict A/B: identical server config (max_num_seqs=8), identical prompts,
# three repeats each. Confirms whether DFlash2 draft=4 helps at 8 sequences
# and where it stops helping.
set -euo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/ab
mkdir -p "$OUT"

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

run () { # port label extra...
  local port="$1"; shift
  local label="$1"; shift
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len 32768 \
    --tensor-parallel-size 2 --max-num-batched-tokens 32768 \
    --max-num-seqs 8 "$@" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 500); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  for rep in 1 2 3; do
    echo "== $label rep$rep"
    $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
      --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
      --dataset-name random --num-prompts 16 --request-rate inf \
      --random-input-len 512 --random-output-len 512 \
      --ignore-eos --save-result --save-detailed \
      --result-filename "$OUT/$label-rep$rep.json" 2>&1 \
      | grep -aE "Output token throughput|Mean TPOT|Mean acceptance length" || true
    sleep 8
  done
  kill -TERM $pid 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu
}

run 38501 plain-8 || true
run 38502 dflash4-8 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":4}' || true
