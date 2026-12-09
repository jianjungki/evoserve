#!/usr/bin/env bash
set -uo pipefail
MODEL=/models/default/Qwen3.8-27B-FP8
VLLM=/opt/vllm/bin/vllm
PY=/opt/vllm/bin/python
OUT=/work/results/tp1
mkdir -p "$OUT"
cleanup_gpu () {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null || true; done
  sleep 10
}
cleanup_gpu

echo "########## TP1 single card, decode-only ##########"
CUDA_VISIBLE_DEVICES=0 $VLLM serve "$MODEL" --host 127.0.0.1 --port 38601 \
  --served-model-name Qwen/Qwen3.8-27B-FP8 --language-model-only \
  --gpu-memory-utilization 0.93 --max-model-len 32768 --tensor-parallel-size 1 \
  --max-num-batched-tokens 32768 --max-num-seqs 64 > "$OUT/tp1.server.log" 2>&1 &
SP=$!
for i in $(seq 1 600); do
  kill -0 $SP 2>/dev/null || { echo "DIED"; tail -25 "$OUT/tp1.server.log"; break; }
  $PY -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:38601/health',timeout=2)" 2>/dev/null && { echo "up"; break; }
  sleep 3
done
grep -aE "Available KV cache memory|kv cache memory in use|Actually" "$OUT/tp1.server.log" | tail -2

$VLLM bench serve --backend openai --base-url http://127.0.0.1:38601 --model Qwen/Qwen3.8-27B-FP8 \
  --tokenizer "$MODEL" --dataset-name random --num-prompts 64 --request-rate inf \
  --random-input-len 128 --random-output-len 1024 --ignore-eos \
  --save-result --save-detailed --result-filename "$OUT/tp1-dec64.json" 2>&1 \
  | grep -aE "Output token throughput|Mean TTFT|Mean TPOT"

$VLLM bench serve --backend openai --base-url http://127.0.0.1:38601 --model Qwen/Qwen3.8-27B-FP8 \
  --tokenizer "$MODEL" --dataset-name random --num-prompts 128 --request-rate inf \
  --random-input-len 128 --random-output-len 1024 --ignore-eos \
  --save-result --save-detailed --result-filename "$OUT/tp1-dec128.json" 2>&1 \
  | grep -aE "Output token throughput|Mean TTFT|Mean TPOT"

kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null; cleanup_gpu
echo "########## TP1 DONE ##########"