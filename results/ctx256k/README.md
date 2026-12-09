# Qwen3.8-27B-FP8: 256k context, multi-turn chat, and DFlash2

All numbers below come from `vllm serve` + `vllm bench serve` on node190
(2 x L20, 44 GB each, 42.97 GiB usable, PCIe only). Receipts are in this
directory; `summary.csv` is generated from them and `figures/` is plotted
from the same data. Nothing here is simulated.

Engine: vLLM `0.35.0rc1.dev133+gf0f2effc1`, image `evoserve:0.1.11`.

## 1. The constraint that decides everything: KV geometry

Measured on one card at `max_model_len=4096`:

```
GPU KV cache size: 52,370 tokens   (10.13 GiB)
=> 203 KiB per token per card
```

That is `16 full-attention layers x 4 KV heads x 256 head_dim x 2 (K,V) x 2 B`.
The other 48 layers are GDN (linear attention) and keep only a constant-size
state, so context length does **not** grow their footprint.

Consequences:

| context | KV at TP1 | KV at TP2 (`draft_tp` split by KV head) |
| :--- | ---: | ---: |
| 4k | 0.8 GiB | 0.4 GiB |
| 128k | 25.4 GiB | 12.7 GiB |
| 256k | 50.8 GiB | 25.4 GiB |

A single card has 42.97 - 27.97 (weights) = ~15 GiB for KV, so **128k and 256k
are impossible at TP1** — not slow, impossible. This is the whole reason the
long-context work runs at TP2. The model's native window
(`max_position_embeddings = 262144`) needs no RoPE extension at 256k.

Measured at TP2 with `gpu_memory_utilization=0.90`:

```
Available KV cache memory: 23.05 GiB
GPU KV cache size: 679,961 tokens
Maximum concurrency for 262,144 tokens per request: 2.59x
```

So 256k is admissible, but only ~2.6 requests deep; 128k gives ~5.2 deep.

## 2. Long context: prefill is the cost, decode is free

Single request, 64 output tokens, TP2:

| context | TTFT | TPOT | output tok/s |
| :--- | ---: | ---: | ---: |
| 8k | 3.6 s | 21.7 ms | 12.86 |
| 128k | 73.8 s | 27.4 ms | 0.85 |
| 256k | 181.5 s | 33.3 ms | 0.35 |

Two things matter here:

* **TTFT scales linearly with context** (~1.4 ms per 1k tokens of prefill) and
  dominates end-to-end time at these depths. 256k costs three minutes before the
  first token.
* **TPOT is nearly flat**: 21.7 -> 27.4 -> 33.3 ms. Decoding a 256k-token
  sequence is only ~1.5x slower per token than an 8k one, because only 16 of 64
  layers attend over history. This is the hybrid architecture paying off.

The practical rule: at 256k, optimize prefill (chunking, prefix reuse, cache
offload); at 4k, optimize decode (concurrency, CUDA Graph, speculation).

## 3. Multi-turn: the prefix cache is the whole game

Workload is the Production Stack `multi-round-qa` shape: N users, M rounds,
one shared system prompt, a per-user context block, and a dialogue that grows
each turn. Run via `evoserve.serving.multiround` against the same engine with
`--enable-prefix-caching`.

| case | round 0 TTFT | rounds 1-3 TTFT | speedup | prefix hit rate |
| :--- | ---: | ---: | ---: | ---: |
| 8 users x 4 rounds | 27.05 s | 0.38 / 0.58 / 0.57 s | ~47x | 74.2% |
| 16 users x 4 rounds (burst) | 25.98 s | 1.09 / 1.15 / 1.19 s | ~22x | 71.2% |
| 4 users x 3 rounds (8k sys + 16k hist) | 18.5 s mean | — | — | 72.9% |

Round 0 pays full prefill for every independent conversation. From round 1 on
almost all of the prompt is a cache hit, so TTFT collapses by one to two orders
of magnitude even while 8-16 conversations are in flight. In production this
means: **route a conversation to the replica that already holds its KV**, and
TTFT stops depending on chat length.

The shared system prompt is the second lever: it is cached once for all users.
A 2k-token shared prefix saved across thousands of requests is worth more than
any kernel tweak.

## 4. DFlash2 speculative decoding: real, and it targets latency

`z-lab/Qwen3.8-27B-DFlash2` (mirror `incoai/...` on ModelScope) is a 5-layer
block-diffusion drafter: 1.92 B params, BF16, 3.6 GiB, `block_size=8`, drafts 7
tokens per verification step, conditioned on target layers 5/19/33/47/61.

vLLM 0.35 in this image **already ships native support**
(`Resolved architecture: DFlash2DraftModel`), so no custom branch is needed:

```yaml
knobs:
  speculative_config:
    method: dflash
    model: /draft            # local path to the downloaded drafter
    num_speculative_tokens: 7
```

Measured, TP2, 512 output tokens per request:

| setting | concurrency | output tok/s | TPOT | acceptance length | accept rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| plain | 1 | 45.88 | 21.37 ms | — | — |
| **DFlash2** | **1** | **81.20 (1.77x)** | **11.83 ms** | **2.65** | **23.6%** |
| plain | 8 | 274.29 | 26.25 ms | — | — |
| DFlash2 | 8 | 266.91 (0.97x) | 24.86 ms | 2.44 | 20.5% |

The shape of the result is the important part:

* At **low concurrency DFlash2 is a large win** — 1.77x throughput and TPOT
  nearly halved, because verifying 8 tokens in one pass is cheap when the card
  is latency-bound and idle.
* At **high concurrency it is throughput-neutral to slightly negative** — the
  card is already bandwidth-saturated (~77% of the 34.7 ms/step floor), so
  drafting adds compute without reducing weight traffic.

So the deployment rule is: **DFlash2 for interactive / long-output / low-QPS
traffic, plain AR for batch / high-QPS traffic.** Run both behind a router that
picks on concurrency.

Round 2 refined the draft length: `num_speculative_tokens=7` was too long (the
7th position accepts ~10%). At 4 tokens, a strict 3-repeat A/B at
`max_num_seqs=8` gives 285/362/305 vs 272/272/272 for plain AR (+12% median),
while at 16 sequences it is 335/312/331 vs 439/439/439 (-26%). Use 4, not 7.

## 5. What the whole stack can reach

| configuration | GPUs | output tok/s | per GPU | TPOT |
| :--- | ---: | ---: | ---: | ---: |
| single L20, frozen baseline (seqs=1, eager) | 1 | 12.61 | 12.6 | 76.2 ms |
| single L20, seqs=8 + CUDA Graph | 1 | 105.13 | 105.1 | 45.0 ms |
| TP2, 4k, seqs=8, 64 out | 2 | 145.40 | 72.7 | 32.6 ms |
| **TP2, 4k, seqs=8, 512 out** | 2 | **274.29** | 137.1 | 26.3 ms |
| TP2 + DFlash2, seqs=1, 512 out | 2 | 81.20 | 40.6 | 11.8 ms |

Against the original single-card baseline, the 512-output TP2 configuration is
**21.7x** end to end, and it is the number to quote for a real long-answer
workload. The 64-output arms understate TP2 because the run ends before the
batch fills (wave-scheduling dominates, as predicted in campaign #4).

TP costs per-GPU efficiency (105 -> 72.7 tok/s/GPU at 64 out) because L20 has no
NVLink, but it is mandatory for context beyond ~64k and unavoidable for 128k+.

## 6. Headroom that remains

Round 2 (`results/sweep/`) has since measured the first three items:

* **Prefill at 256k (181 s)** is the biggest single number in this report, but
  raising the chunk size from 16k to 32k moved TTFT by under 1% (181.6 -> 182.0 s).
  The cost is the 16 full-attention layers reading 256k of KV plus the GDN scan,
  not scheduler chunking. Prefill CUDA Graph capture remains untested but the
  chunking result makes a large win unlikely.
* **`--kv-cache-dtype fp8`** is the real long-context lever: KV grows from
  679,961 to 1,286,475 tokens (2.59x -> 4.91x concurrency at 256k) and TPOT drops
  from 33.3 to 27.3 ms at 256k / 27.4 to 24.4 ms at 128k. TTFT is ~8% worse
  because the prompt KV has to be quantized on the way in. Two concurrent 128k
  requests are now admissible (122.7 s TTFT).
* **Concurrency at 4k keeps scaling well past 12**: 16 seqs = 440 tok/s,
  32 = 529, 64 = **746**, 128 = 747 (flat). 64 is the knee.
* **TP4** halves per-card weight traffic again (~8.7 ms/step floor) but doubles
  the PCIe all-reduce cost; expect a smaller multiple than TP2 gave.
* **DFlash2 acceptance** is 2.4-2.65 here versus 4-5 in the model card, which is
  measured on H200 with human-written prompts. Random token-salad prompts
  understate acceptance; rerun on a real workload before trusting 2.6.
  Draft length matters more than the card suggests: 7 tokens gave 0.97x at
  8 seqs, but **4 tokens gives a +12% median** (strict 3-rep A/B) at 8 seqs and
  still loses 26% at 16 seqs. It is a latency tool.

## 7. Reproducing

```bash
# context ladder (TP2, one server per depth)
kubectl cp deploy/ladder.sh ai-services/evoserve-debug-2gpu:/tmp/ladder.sh
kubectl exec -n ai-services evoserve-debug-2gpu -- bash /tmp/ladder.sh

# multi-turn chat
kubectl cp deploy/multiturn.sh ai-services/evoserve-dflash:/tmp/multiturn.sh
kubectl exec -n ai-services evoserve-dflash -- bash /tmp/multiturn.sh

# DFlash2
kubectl cp deploy/dflash.sh ai-services/evoserve-dflash:/tmp/dflash.sh
kubectl exec -n ai-services evoserve-dflash -- bash /tmp/dflash.sh

# plots
python deploy/tools/plot_longctx.py results/ctx256k
```

## 8. Honest limits

* Single node, PCIe-only L20s; do not extrapolate absolute numbers to
  H200/B200 where FP8 tensor cores and NVLink change both terms of the ratio.
* The 32k ladder point is missing: `max_model_len=32768` with a 32768-token
  prompt plus 64 output tokens is correctly rejected by the server
  (`262145 > 262144` style bound). 8k/128k/256k bracket it.
* DFlash2 acceptance on random prompts is a lower bound; the model card's 4-5
  comes from coding/math benchmarks with real text.
* Multi-turn TTFT is measured with streaming SSE and `temperature=0`; it is
  per-turn wall-clock to first token, not a server-side TTFT metric.
