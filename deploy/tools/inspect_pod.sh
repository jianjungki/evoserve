#!/usr/bin/env bash
# Inspect a running campaign/X pod without relying on inline shell quoting.
POD="${1:?usage: inspect_pod.sh POD [tail_bytes]}"
NS="${NS:-ai-services}"
TAIL="${2:-2000}"

kubectl exec -n "$NS" "$POD" -- bash -lc '
set -u
echo "== processes =="
ps -eo pid,etimes,rss,args --sort=-rss | grep -E "vllm|evoserve|python" | grep -v grep | head -5
echo "== gpu =="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "== receipts dir =="
ls -lt /work/results/serving 2>/dev/null | head -5
echo "== newest log tail =="
newest=$(ls -t /work/results/serving/*.log 2>/dev/null | head -1)
if [ -n "${newest:-}" ]; then
  echo "file=$newest"
  tail -c '"$TAIL"' "$newest"
else
  echo "no vllm log yet"
fi
'
