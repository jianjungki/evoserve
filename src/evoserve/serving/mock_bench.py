"""A tiny OpenAI-compatible benchmark client for offline plumbing tests.

It is not ``vllm bench serve`` and its numbers are meaningless. It exists so
the start/measure/verify/receipt path can be exercised without a GPU.
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .vllm import VLLMBenchmark


def _one_request(base_url: str, model: str, prompt_len: int, output_len: int) -> dict[str, Any]:
    rng = random.Random(f"{base_url}:{prompt_len}:{output_len}")
    prompt = " ".join(rng.choice(("alpha", "beta", "gamma", "delta", "epsilon")) for _ in range(prompt_len))
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": output_len,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base_url + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    token_times: list[float] = []
    with urllib.request.urlopen(request, timeout=30) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("choices"):
                token_times.append(time.perf_counter() - start)
    if not token_times:
        raise RuntimeError("stub server returned no tokens")
    return {
        "ttft": token_times[0],
        "itls": [b - a for a, b in zip(token_times, token_times[1:])],
        "latency": time.perf_counter() - start,
    }


def benchmark_report(
    *,
    base_url: str,
    model: str,
    num_prompts: int,
    input_len: int,
    output_len: int,
    **_ignored: Any,
) -> VLLMBenchmark:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(
            pool.map(
                lambda _: _one_request(base_url, model, input_len, output_len),
                range(num_prompts),
            )
        )
    duration = time.perf_counter() - started
    total_output = sum(len(row["itls"]) + 1 for row in rows)
    tpot = [
        sum(row["itls"]) / len(row["itls"]) * 1000.0
        for row in rows
        if row["itls"]
    ]
    return VLLMBenchmark(
        duration_s=duration,
        output_throughput=total_output / duration,
        request_throughput=len(rows) / duration,
        mean_ttft_ms=sum(row["ttft"] for row in rows) / len(rows) * 1000.0,
        mean_tpot_ms=sum(tpot) / len(tpot) if tpot else 0.0,
        mean_e2el_ms=sum(row["latency"] for row in rows) / len(rows) * 1000.0,
        completed=len(rows),
        failed=0,
        total_input=num_prompts * input_len,
        total_output=total_output,
        ttfts=tuple(row["ttft"] * 1000.0 for row in rows),
        itls=tuple(tuple(x * 1000.0 for x in row["itls"]) for row in rows),
        e2els_s=tuple(row["latency"] for row in rows),
    )
