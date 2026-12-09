#!/usr/bin/env bash
set -euo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/dflash
mkdir -p "$OUT"

bench_one () { # port spec_json label
  local port="$1" spec="$2" label="$3"
  local args=()
  if [ -n "$spec" ]; then args=(--speculative-config "$spec"); fi
  $VLLM serve "$MODEL" --host 127.0.0.1 --port $port \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len 16384 \
    --tensor-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 1 \
    "${args[@]}" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 500); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -20 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  echo "== $label"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts 8 --random-input-len 512 --random-output-len 512 \
    --ignore-eos --save-result --save-detailed --result-filename "$OUT/$label.json" 2>&1 | grep -E "Output token throughput|Mean TTFT|Mean TPOT|Acceptance"
  kill -TERM $pid 2>/dev/null || true
  sleep 10
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null || true; done
  sleep 12
}

bench_one 37301 "" plain-seq1
bench_one 37302 '{"method":"dflash","model":"/draft","num_speculative_tokens":7}' dflash-seq1
echo "== done"
