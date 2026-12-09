#!/usr/bin/env bash
# Round 2 sweep: close the remaining headroom identified in results/ctx256k.
#
#   A. fp8 KV cache      -> halves KV/token, should double 256k concurrency
#   B. 32k prefill chunk  -> fewer scheduler iterations for a 256k prompt
#   C. 16 concurrent 4k   -> does TP2 still scale past 8 sequences?
#   D. DFlash2 draft=3/4  -> acceptance decays hard after position 1
#
# All arms use the same 2x L20 pod and the same bench shape as the campaign,
# so numbers are directly comparable to results/ctx256k/summary.csv.
set -euo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/sweep
mkdir -p "$OUT"

cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 12
}

start_server () { # port label extra_args...
  local port="$1"; shift
  local label="$1"; shift
  echo "== start $label (port $port) $*"
  $VLLM serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
    --gpu-memory-utilization 0.90 --max-model-len 262144 \
    --tensor-parallel-size 2 "$@" > "$OUT/$label.server.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 400); do
    kill -0 $pid 2>/dev/null || { echo "$label DIED"; tail -30 "$OUT/$label.server.log"; return 1; }
    $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$port/health',timeout=2)" 2>/dev/null && break
    sleep 3
  done
  echo "-- $label KV geometry:"
  grep -aE "GPU KV cache size|Maximum concurrency|Available KV cache" "$OUT/$label.server.log" | tail -3
}

bench () { # port label prompts in out seqs file
  local port="$1" label="$2" prompts="$3" input="$4" output="$5" seqs="$6" file="$7"
  echo "== bench $label : ${prompts}x${input}in/${output}out seqs=$seqs"
  $VLLM bench serve --backend openai --base-url "http://127.0.0.1:$port" \
    --model Qwen/Qwen3.8-27B-FP8 --tokenizer "$MODEL" \
    --dataset-name random --num-prompts "$prompts" \
    --random-input-len "$input" --random-output-len "$output" \
    --ignore-eos --save-result --save-detailed \
    --result-filename "$OUT/$file.json" 2>&1 \
    | grep -aE "Request throughput|Output token throughput|Mean TTFT|Mean TPOT|Accepted|acceptance" || true
}

# ---------- A: fp8 KV cache, 256k still admissible? ----------
start_server 38001 kvfp8 --kv-cache-dtype fp8 \
  --max-num-batched-tokens 16384 --max-num-seqs 4
bench 38001 kvfp8-256k 1 261120 64 1 a-kvfp8-256k
bench 38001 kvfp8-128k-512out 1 131072 512 1 a-kvfp8-128k-512out
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

# ---------- B: 32k prefill chunk on bf16 KV ----------
start_server 38002 prefill32k --max-num-batched-tokens 32768 --max-num-seqs 4
bench 38002 prefill32k-256k 1 261120 64 1 b-prefill32k-256k
bench 38002 prefill32k-128k 1 131072 64 1 b-prefill32k-128k
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

# ---------- C: 16 concurrent sequences at 4k ----------
start_server 38003 seqs16 --max-num-batched-tokens 32768 --max-num-seqs 16
bench 38003 seqs16-4k-512out 16 512 512 16 c-seqs16-4k-512out
bench 38003 seqs16-4k-512out-32p 32 512 512 16 c-seqs16-4k-512out-32p
kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu

# ---------- D: fewer DFlash2 draft tokens at high concurrency ----------
for n in 3 4; do
  start_server $((38010 + n)) "dflash$n" --max-num-batched-tokens 32768 --max-num-seqs 8 \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/draft\",\"num_speculative_tokens\":$n}"
  bench $((38010 + n)) "dflash${n}-s8-512out" 16 512 512 8 "d-dflash${n}-s8-512out"
  bench $((38010 + n)) "dflash${n}-s1-512out" 8 512 512 1 "d-dflash${n}-s1-512out"
  grep -aE "Acceptance|acceptance" "$OUT/dflash$n.server.log" | tail -4 || true
  kill -TERM %1 2>/dev/null || true; wait 2>/dev/null || true; cleanup_gpu
done

echo "== sweep done"
ls -l "$OUT"
