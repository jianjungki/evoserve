#!/usr/bin/env bash
set -uo pipefail
export PATH=/opt/vllm/bin:$PATH
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/fp8kv
mkdir -p "$OUT"
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
sleep 8
$VLLM serve "$MODEL" --host 127.0.0.1 --port 38901 --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --language-model-only --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --kv-cache-dtype fp8 > "$OUT/fp8kv2.server.log" 2>&1 &
SP=$!
for i in $(seq 1 700); do
  kill -0 $SP 2>/dev/null || { echo "DIED"; grep -aE "ERROR|No such file" "$OUT/fp8kv2.server.log" | tail -5; break; }
  $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:38901/health',timeout=2)" 2>/dev/null && { echo "up"; break; }
  sleep 3
done
if $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:38901/health',timeout=2)" 2>/dev/null; then
  for c in 64 128; do
    echo "== fp8kv-c$c"
    $VLLM bench serve --backend openai --base-url http://127.0.0.1:38901 --model Qwen/Qwen3.8-27B-FP8 \
      --tokenizer "$MODEL" --dataset-name random --num-prompts $c --request-rate inf \
      --random-input-len 128 --random-output-len 1024 --ignore-eos \
      --save-result --save-detailed --result-filename "$OUT/fp8kv-c$c.json" 2>&1 \
      | grep -aE "Output token throughput|Mean TTFT|Mean TPOT" || true
  done
fi
kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
echo "FP8KV DONE"