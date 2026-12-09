#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/vllm/bin:$PATH" HF_HUB_OFFLINE=1

MODEL=${MODEL_PATH:-/models/default/Qwen3.8-27B-FP8}
DRAFT=${DRAFT_PATH:-/draft}
SERVED=${SERVED_NAME:-Qwen/Qwen3.8-27B-FP8}
OUT=${1:?provide a new results directory}
PORT=${PORT:-38531}
BASE_URL="http://127.0.0.1:$PORT"
REPEATS=${REPEATS:-3}
mkdir "$OUT"

server_pid=
stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        for attempt in {1..30}; do
            kill -0 -- "-$server_pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_arm() {
    local arm=$1
    shift
    echo "Starting $arm"
    setsid vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
        --served-model-name "$SERVED" --language-model-only \
        --tensor-parallel-size 2 --max-num-seqs 16 \
        --gpu-memory-utilization 0.90 --max-model-len 32768 \
        --max-num-batched-tokens 32768 "$@" > "$OUT/$arm.server.log" 2>&1 &
    server_pid=$!
    local ready=0
    for attempt in {1..300}; do
        kill -0 "$server_pid" 2>/dev/null || break
        if python -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2).close()' \
            "$BASE_URL/health" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 2
    done
    if (( ! ready )); then
        tail -40 "$OUT/$arm.server.log" >&2
        return 1
    fi

    for concurrency in 1 4 8 16; do
        for ((repeat=1; repeat<=REPEATS; repeat++)); do
            local run="$arm-c$concurrency-r$repeat"
            echo "Measuring $run"
            if ! vllm bench serve --backend openai --base-url "$BASE_URL" \
                --model "$SERVED" --tokenizer "$MODEL" --dataset-name random \
                --random-input-len 512 --random-output-len 256 --random-range-ratio 0 \
                --num-prompts "$((2 * concurrency + 2))" --num-warmups "$concurrency" \
                --request-rate inf --max-concurrency "$concurrency" \
                --temperature 0 --seed "$repeat" --ignore-eos --disable-tqdm \
                --percentile-metrics ttft,tpot,e2el --metric-percentiles 95,99 \
                --save-result --result-dir "$OUT" --result-filename "$run.json" \
                > "$OUT/$run.bench.log" 2>&1; then
                tail -40 "$OUT/$run.bench.log" >&2
                return 1
            fi
            python -c 'import json, sys; data = json.load(open(sys.argv[1])); assert data["failed"] == 0 and data["completed"] == int(sys.argv[2]), data; print(round(data["output_throughput"], 2), "tok/s")' \
                "$OUT/$run.json" "$((2 * concurrency + 2))"
        done
    done
    stop_server
}

spec=$(python -c 'import json, sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=4)))' "$DRAFT")
# The 2026-12-10 sweep pinned the crossover at batch 16: draft=4 is a net win
# up to 16 in flight and a net loss from 32 on, so the dynamic arm is meant to
# show draft off above the crossover. It is the losing baseline for the fixed
# dflash4 arm at high concurrency, not a recommendation.
dynamic=$(python -c 'import json, sys; spec = json.loads(sys.argv[1]); spec["num_speculative_tokens_per_batch_size"] = [[1, 16, 4], [17, 64, 0]]; print(json.dumps(spec))' "$spec")
python -c 'import importlib.metadata; print(importlib.metadata.version("vllm"))' > "$OUT/vllm-version.txt"
{ printf '%s\n' "$MODEL" "$DRAFT" "$SERVED" "$spec" "$dynamic"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$OUT/environment.txt"
run_arm plain
run_arm dflash4 --speculative-config "$spec"
run_arm dynamic --speculative-config "$dynamic"
