#!/usr/bin/env bash
# DFlash2 draft-length sweep. Runs inside a pod that mounts the drafter at
# /draft (the debug pod does not), e.g. evoserve-dflash.
#
# The earlier campaign used num_speculative_tokens=7 and measured 1.77x at
# seqs=1 but 0.97x at seqs=8, with acceptance decaying hard after position 1.
# Shorter draft lengths trade less wasted verification for a lower ceiling.
set -euo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/dflash-sweep
mkdir -p "$OUT"

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

start_server () { # port label extra...
  local port="$1"; shift
  local label="$1"; shift
  echo "== start $label"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len 16384 \
    --tensor-parallel-size 2 --max-num-batched-tokens 32768 \
    "$@" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 400); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
}

bench () { # port label prompts seqs
  local port="$1" label="$2" prompts="$3" seqs="$4"
  echo "== bench $label : ${prompts}x512in/512out seqs=$seqs"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts "$prompts" \
    --random-input-len 512 --random-output-len 512 \
    --ignore-eos --save-result --save-detailed \
    --result-filename "$OUT/$label.json" 2>&1 \
    | grep -aE "Output token throughput|Mean TTFT|Mean TPOT|Accepted|acceptance" || true
}

start_server 38101 plain --max-num-seqs 8
bench 38101 plain-s1 8 1
bench 38101 plain-s8 16 8
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

for n in 3 4 5; do
  start_server $((38110 + n)) "dflash$n" --max-num-seqs 8 \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/draft\",\"num_speculative_tokens\":$n}"
  bench $((38110 + n)) "dflash${n}-s1" 8 1
  bench $((38110 + n)) "dflash${n}-s8" 16 8
  grep -aE "Acceptance|acceptance|accept_len" "$OUT/dflash$n.server.log" | tail -4 || true
  kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu
done

echo "== dflash sweep done"
ls -l "$OUT"
