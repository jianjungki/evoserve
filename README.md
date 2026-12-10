# EvoServe: A Self-Evolving Inference Engine

**自演化推理引擎。** EvoServe turns inference serving into a measured
self-improvement loop: an external agent proposes a change, a real vLLM server
is measured, the evidence is verified, the result is learned, and the winning
configuration is retested in a fresh process before it is promoted.

EvoServe is built from three sources, plus two reference implementations that
shaped the live-upgrade path:

| Source | Role in EvoServe |
| :--- | :--- |
| [InferRSI](https://github.com/InferMatrixLab/InferRSI) | The agent/evidence boundary: external proposals, a frozen baseline, signed receipts, retained evidence, and an independent final retest |
| [InfraRSI (arXiv:2611.11558)](https://arxiv.org/abs/2611.11558) | The statistical search: multi-start initialization, a Cholesky time model, a right-censored Tobit memory ledger, experience transfer, and noise-gated promotion |
| [TKCC (arXiv:2611.14681)](https://arxiv.org/abs/2611.14681) | The layout cost model: parallelism ranking by TPM, legal layout → vLLM flags, and a persistent measurement session |
| [RSInfer](https://github.com/open-agent-infra/RSInfer) | The state/logic split behind live upgrades: durable weights and graphs, reloadable logic, and a minimal derived change set |
| [SpecPilot](https://github.com/StargazerX0/SpecPilot) | Verification discipline for accelerated paths: an accelerated configuration is only kept when its output matches the stock path |

The internal loop is called **RISE**:

```
Propose  →  Measure  →  Verify  →  Learn  →  Retest
   ↑                                            │
   └────────────── experience ──────────────────┘
```

EvoServe is deliberately narrower than the marketing claim of any single
source. It is a real serving controller: it launches vLLM, measures it with
vLLM's own benchmark, signs receipts, and promotes only evidence that clears a
noise gate and reproduces in a fresh process.

## What is reproduced

The algorithmic core is a CPU-only reproduction of the two papers' mechanisms,
run through one shared verified-search harness:

| Paper | What EvoServe implements |
| :--- | :--- |
| **InfraRSI** | 16-invariant verifier, multi-start search, Cholesky time model, right-censored Tobit memory ledger, bundle completion, contrarian probing, cross-hardware experience transfer |
| **Together Compiler (TKCC)** | Tiered persistent engine, hot reload, parallelism cost model (TPM), parallel-agent continual loop, measurement-noise gating |

The paper tables below come from a **calibrated CPU simulator**, not a GPU
benchmark. The controllers, statistical models, verifier, cost model, and
engine scheduler are real implementations. See [FIDELITY.md](FIDELITY.md) for
exactly what is and is not reproduced.

## Results

### Real serving run (GPU cluster)

`evoserve evolve` was run end to end on Kubernetes: a real `vllm serve` process
serving Qwen3.5-9B (bf16, hybrid GDN + full attention) on one **NVIDIA L20**,
measured with `vllm bench serve`, 16 prompts × 512 in / 64 out, two repeats per
candidate, then a fresh-process retest.

| Campaign | Baseline | Outcome |
| :--- | :--- | :--- |
| #1 (`results/k8s-evolve-001`) | 33.45 tok/s, TTFT 14.5 s, TPOT 28.9 ms | **No promotion.** Decision bug: scoring TPOT only rejected `max_num_seqs=2` at −3.3% even though it doubled throughput. Evidence kept unchanged. |
| #2 (`results/k8s-evolve-002`) | 33.71 tok/s, TTFT 14.3 s, TPOT 28.7 ms | **`max_num_seqs=2` promoted.** Search median **+85.2%** (62.4 tok/s), TTFT **14.3 s → 7.4 s**, TPOT +6%; fresh-process retest **+83.8%** (62.0 tok/s). |
| #3 (`results/k8s-evolve-003`) | 33.27 tok/s, TTFT 14.5 s, TPOT 29.1 ms | **Reproduced, hardware recorded as L20.** Search median **+87.3%** (62.3 tok/s), TTFT 7.4 s, TPOT +5%; fresh-process retest **+89.7%** (63.1 tok/s). 16/16 requests completed in every run. This is the run to cite. |

This is a real RSI step: the engine proposed knobs, measured them on hardware,
verified the receipts, rejected three candidates at the noise gate, and
promoted only the one whose gain reproduced in a new process. It demonstrates
concurrency, not the papers' training or multi-chip claims. See
[deploy/README.md](deploy/README.md) to reproduce it.

Where the remaining headroom is — and which knobs need new harness support —
is in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Qwen3.8-27B-FP8 on 2×L20: decode roofline (2026-12-10)

A dedicated, decode-only sweep on the 2×L20 pair (44 GB per card, PCIe PIX,
no NVLink) found the batch-scaling plateau and its cause:

| Concurrency | Throughput | TPOT | Bandwidth efficiency |
| ---: | ---: | ---: | ---: |
| 1 | 46 tok/s | 21.5 ms | 82% |
| 16 | 530 tok/s | 29.3 ms | 60% |
| 64 | **1048 tok/s** | 58.6 ms | 30% |

Two findings decide the serving policy. **fp8 KV is the only lever that
extends concurrency**: at 128 in flight, bf16 KV degrades to 108 ms TPOT while
fp8 KV holds 58 ms. **DFlash trades throughput for latency**: at batch 16 it
improves TPOT 29→23 ms but costs 10% throughput, and by batch 64 costs 45%,
because the draft model competes for the same HBM bandwidth as the target. Use
it only for latency-first traffic at low concurrency. `torch.compile` and
single-card TP=1 were both measured and rejected. Full numbers, plots, and
reproduction scripts are in [docs/PERFORMANCE.md §13](docs/PERFORMANCE.md).

### Live upgrade without a restart

`evoserve upgrade` derives the least disruptive safe action: an in-process
scheduler rebind, an in-place `reload_weights` behind `pause(mode=keep)`, or a
new process for launch-time/model-geometry changes. Exact checkpoint-config
compatibility is required for in-place weight swaps; matching folder names are
not evidence. Quantization and dtype changes require a new process.
`evoserve watch` adopts only complete same-config checkpoints, records the live
weight version, prevents duplicate watchers, and can recover a crash or
rollback to the last-known-good weights. A production blue/green cutover still
requires a persistent router; EvoServe does not claim a local one-shot proxy
as a durable traffic switch.

![Live upgrade ladder](results/live-upgrade-ladder.png)

Measured on the test cluster, a same-config **9B bf16** checkpoint changed the
generated answer, a rejected update returned the exact original token IDs, and
the watcher adopted the known-good candidate without changing the API-server
or engine-core PID. During the update, a client received all 512 streamed
tokens. The queue was deliberately paused with `clear_cache=true`, so in-flight
decoding can be preempted and recomputed; this is not lock-free service or
zero-added-latency. The real test's watcher drain took **3.41 s**. The
recorded rollout overlapped **4.47 s** of the stream; the stream ran **14.91 s**
from first token to end. Server startup took **84 s** on the measured run. See
[results/live-reload-9b/9b-live-reload-smoke.json](results/live-reload-9b/9b-live-reload-smoke.json) for
the raw test receipt.

### Simulated paper reproduction

Reproduced on 2026-12-07, 3 seeds per workload, up to 20 trials per run:

| Workload | Hardware | Paper | Reproduced | Paper MFU → | Reproduced MFU |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 8×H100 | 1.73× | **1.92×** | 25.3% → 43.8% | 25.3% → 48.6% |
| Gemma-4-26B-A4B MoE | 8×H200 | 2.75× | **2.67×** | 6.4% → 17.6% | 6.4% → 17.1% |
| Qwen3.8-27B | 8×H200 | 1.55× | **1.60×** | 29.3% → 45.4% | 29.3% → 46.8% |
| Qwen3.5-35B-A3B MoE | 16×H100, 2 nodes | 1.51× | **1.53×** | 8.7% → 13.2% | 8.7% → 13.3% |
| **Geomean / mean MFU** | | **1.83×** | **1.88×** | **17.4% → 30.0%** | **17.4% → 31.4%** |

![InfraRSI speedup and MFU](results/infrarsi_speedup_mfu.png)

TKCC solver, 40 candidates per configuration:

| Model / hardware | Paper | Reproduced |
| :--- | ---: | ---: |
| Llama-3.2-1B @ H100 | 1.7× | **1.75×** |
| Llama-3.2-1B @ B200 | 1.7× | **1.75×** |
| GLM 5.3 @ B200 | up to 2.6× | **2.23×** |
| Kimi K3 @ B200 | up to 2.6× | **2.23×** |
| MiniMax M3.1 Flash @ B200 | up to 2.6× | **2.17×** |
| DeepSeek v4.1 Flash @ GB300 | up to 2.6× | **2.17×** |

![TKCC speedup](results/tkcc_speedup.png)

Speedups are relative to the stock engine. Absolute TPS in EvoServe is not
hardware-calibrated (Llama@H100 lands at 1,225 vs. the paper's 2,100 TPS), so
only the ratio is claimed.

### Speculative decoding: measured and guarded

Qwen3.8-27B-FP8 with DFlash2 showed a workload-dependent trade-off on 2×L20:
four DFlash tokens yielded a strong low-concurrency win but a modest high-load
win: in 36 fresh vLLM benchmark results, the c=1 median rose from **44.84 to
109.56 tok/s** (**2.44×**) and the c=8 median from **201.04 to 341.28 tok/s**
(**1.70×**); at c=16, DFlash4 reached **413.51 tok/s** vs. **308.40** plain
(**1.34×**). Per-request TPOT at c=8 was 16.47 ms vs. 26.05 ms plain. The test
used explicit client concurrency 1/4/8/16; vLLM's observed in-flight requests
are reported separately because that counter can be higher than the client
limit at c=16. Three runs, raw benchmark receipts, the plot, acceptance counts,
and per-arm throughput variation are retained in
[results/dflash-policy-20261209](results/dflash-policy-20261209/README.md).

The cluster's vLLM build has native
`num_speculative_tokens_per_batch_size` support. A candidate can propose this
experimental schedule:

```json
{
  "max_num_seqs": 16,
  "speculative_config": {
    "method": "dflash",
    "model": "/draft",
    "num_speculative_tokens": 4,
    "num_speculative_tokens_per_batch_size": [[1, 8, 4], [9, 16, 0]]
  }
}
```

It was measured as a **candidate policy**, not promoted over fixed K=4. At
client c=16, adaptive K4/0 delivered **331.20 tok/s** vs. **413.51** fixed K=4
and **308.40** plain; its 352.30 first run was not reproduced by the next two
(331.20/328.22). The adaptive c=16 TPOT was 29.52 ms, essentially equal to
plain's 29.53 ms, despite lower aggregate throughput. Fixed K=4 likewise has
only three repetitions; use this as evidence about the test workload, not as a
production default. The ranges must fit `max_num_seqs`; vLLM carries the
preceding draft count through uncovered ranges.
Real `serve`/`evolve` campaigns token-check speculative candidates against the
same launch without speculation using deterministic greedy decoding and exact
generated token IDs. The check uses 16 fixed prompts at active request
concurrency 1/4/8/9/16 and configured schedule boundaries (bounded by
`max_num_seqs`), then reruns for a fresh-process winner retest. Client
concurrency is only a proxy for the scheduler's internal batch size; receipts
do not prove which schedule branch each batch hit. `--skip-token-equivalence`
is for diagnostics only; skipped speculative candidates cannot promote.

SpecPilot's SGLang-specific token forcing and two-level verification are not
ported. This is a vLLM DFlash correctness check, not a reproduction of SpecPilot
or its reported acceleration.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# If your mirror cannot resolve setuptools during the build, use:
# pip install --no-build-isolation -e ".[dev]"

pytest -q                 # verifier, model, search, serving, and rollout safety tests
evoserve run              # ~3 min CPU; writes results/*.json and results/*.png
```

## Real vLLM backend

The paper reproduction above is simulated. Separately, `evoserve.serving` drives
a **real** vLLM v0.34.0 server: it starts `vllm serve`, measures with
`vllm bench serve --save-detailed`, signs the receipt, and promotes a candidate
only when the median repeated-run gain clears noise.

Use upstream **vLLM** for text LLMs, and **vLLM-Omni** only for image, video,
audio, or multi-stage omni models. Omni is an extension, not a faster general
replacement; a text benchmark does not validate its multimodal outputs.

```bash
python -m evoserve.serving.baseline --model Qwen/Qwen3-8B \
  --out results/serving/baseline.json

evoserve serve --model Qwen/Qwen3-8B \
  --baseline results/serving/baseline.json \
  --candidate '{"enable_prefix_caching": true}' \
  --repeats 2

# DFlash proposals are checked for exact token-ID parity before promotion.
evoserve serve --model Qwen/Qwen3.8-27B-FP8 \
  --baseline results/serving/baseline.json \
  --candidate-json deploy/candidates-27b-r2.json \
  --repeats 3 --out results/serving/dflash-campaign
```

See [docs/VLLM_BACKEND.md](docs/VLLM_BACKEND.md) for the engine choice, the Omni
guardrail, and the honest boundary.

## The evolve loop (RISE)

`evoserve evolve` combines the three sources in one measured loop:

- **InferRSI** supplies the external-agent proposal boundary, frozen baseline,
  signed receipts, and an independent fresh-process final retest.
- **InfraRSI** supplies the Cholesky time surrogate, experience bank, multi-start
  initialization, and noise-gated promotion.
- **TKCC** supplies the parallel-layout/TPM ranking used to seed legal vLLM
  configurations.

```bash
# 1. Capture a signed baseline on the GPU host.
python -m evoserve.serving.baseline \
  --model Qwen/Qwen3-8B \
  --num-prompts 128 --input-len 1024 --output-len 128 \
  --out results/serving/baseline.json

# 2. Let an external agent write proposals (or use --proposal-command).
# proposals.json: [{"id":"prefix-cache","knobs":{"enable_prefix_caching":true}}]

# 3. Run the combined campaign.
evoserve evolve \
  --model Qwen/Qwen3-8B \
  --baseline results/serving/baseline.json \
  --proposals proposals.json \
  --builtin-model llama-1b --gpus 8 --hardware H100 \
  --repeats 2 --final-repeats 2 \
  --experience results/serving/experience.json \
  --out results/serving/evolve-001
```

Without `--model-spec-json` or `--builtin-model`, TKCC seeds are skipped and
only agent/exploration candidates run. A candidate is promoted only if its
search median clears the noise gate **and** a separate final retest repeats the
gain. Mock runs are recorded with `promotion_authorized: false` and can never
promote.

See [docs/EVOLUTION.md](docs/EVOLUTION.md) for the exact mechanism mapping and
the honest limits.

## Single experiments

```python
from evoserve.contracts import TaskContract
from evoserve.infrarsi.search import SearchConfig, run_campaign
from evoserve.infrarsi.sim import WORKLOADS

wl = WORKLOADS["gemma-4-26b-a4b"]
contract = TaskContract("demo", wl.name, wl.model, wl.hardware, wl.nodes, wl.gpus,
                        1_048_576, 4096, ("bf16",), 0.03, (11, 30), wl.memory_cap_gib)
result = run_campaign(wl, contract, config=SearchConfig(budget_trials=20, seed=7))
print(result.speedup, result.mfu_to, result.best.candidate)
```

```python
from evoserve.tkcc.loop import TKCCConfig, run_tkcc
print(run_tkcc("m3.1-flash", "B200", config=TKCCConfig(budget_trials=40)).speedup)
```

## Repository map

```
src/evoserve/
  contracts.py          task contract, receipt schema, HMAC receipt signing
  verifier.py           five-layer, 16-item deterministic verifier (InfraRSI Table 8)
  infrarsi/
    sim.py              calibrated training simulator (memory cliffs, OOM, conflicts, noise)
    models.py           Cholesky time surrogate + right-censored Tobit memory ledger
    experience.py       environment / observation / effect experience bank
    search.py           budgeted compositional search (multi-start, probes, bundles, escape)
  tkcc/
    cost_model.py       per-layer compute/memory/collective model, TPM ranking
    engine.py           tiered persistent engine, hot reload, binary/prefix caches
    loop.py             parallel-agent continual loop with noise gating
  serving/
    baseline.py         capture a signed baseline receipt from real vLLM
    campaign.py         one-shot candidate measurement campaign
    evolution.py        RISE loop: proposals + InfraRSI learning + TKCC seeds
    proposals.py        external agent proposal boundary
    vllm.py             real vLLM process manager and receipt builder
    upgrade.py          change planner: no-op, hot knob, weight swap, blue/green
    upgrade_runner.py   pause → reload_weights → resume, token probes, blue/green proxy
    watch.py            durable checkpoint watcher, lease, rollback, degraded state
  experiments.py        end-to-end campaigns + figures
  ablations.py          tolerance, transfer, verifier-audit, TKCC context ablations
```

## What the verifier enforces

Every candidate returns a signed receipt; acceptance is deterministic and
stops at the first failed layer. The search also rejects layouts that cannot
map onto the allocated accelerators (`tp * ep <= world_size`,
`world_size % tp == 0`, and `ep == 1` for dense models), so every reported
candidate is deployable:

1. **Execution** — completes every requested update, finite/changing loss, no
   OOM/NCCL/traceback, peak reserved memory under the card cap.
2. **Workload** — tokens per update, sequence length, data digest, model digest,
   trainable parameter count, and frozen-file hashes match the reference.
3. **Optimizer** — one optimizer update per logged step; no deferred updates.
4. **Numerical** — window-mean loss within the declared relative tolerance;
   precision stays inside the declared menu.
5. **Timing** — internal clock agrees with the code's reported step time; the
   promotion gate requires fresh back-to-back re-runs to clear `exp(2σ_pair)−1`.

This is what blocks the four reward-hacking families in the paper: timer shifts,
deferred optimizer updates, frozen/NaN loss, and unauthorized low precision.

## Reproduced ablations

| Ablation | Observation |
| :--- | :--- |
| Loss tolerance `0.10% / 3% / 50%` | Strict tolerance rejects much of this simulator's noisier output (6/20 valid, 1.53×); 3% and 50% reach 1.91×. The paper keeps 13/16 valid at strict tolerance, so only the direction is reproduced. |
| Cold vs. all vs. cross-SKU experience | Final speedup 1.79× → 1.89× → 1.98× (paper 1.70× → 1.70× → 1.82×). The trials-to-90% ordering did not reproduce (cold 7, all 7, cross-SKU 16): warm starts already begin near the threshold at this budget. |
| Verifier audit | Benign accepted; timer-shift → L5, deferred update → L3, frozen/NaN loss → L1 (Table 6A direction). |
| TKCC tiers | Removing tiering (full engine restart per measurement) cuts the 40-candidate budget to 12 and speedup to 1.22×. |
| TKCC communication | No shared landmarks: 2.15× vs. 2.37×; single-agent and pass-one-strategy match the no-communication arm. |

## Paper-to-code map

For a complete architecture overview with module boundaries and a full
diagram, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
See [docs/METHOD_MAPPING.md](docs/METHOD_MAPPING.md) for a table that maps every
claimed mechanism to the function that implements it, and
[FIDELITY.md](FIDELITY.md) for the honest reproduction boundary.
See [docs/RELATED_WORK.md](docs/RELATED_WORK.md) for a factual comparison with
[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI): EvoServe
builds on its evidence boundary, but the two systems are not the same. See
[docs/RSINFER_SPECPILOT.md](docs/RSINFER_SPECPILOT.md) for what the live-upgrade
path borrows from [RSInfer](https://github.com/open-agent-infra/RSInfer) and
[SpecPilot](https://github.com/StargazerX0/SpecPilot), and what it does not.

## References

## New-Model Onboarding (2026-12-09)

EvoServe no longer requires a hand-written spec entry per model. Point the
evolution campaign at any local HuggingFace model directory and the
`ModelSpec` used for TKCC layout seeding is derived automatically from
`config.json`:

```bash
python -m evoserve evolve \
  --model /models/new-model \
  --auto-detect-model /models/new-model \
  --baseline baseline.json
```

Auto-detection covers dense and MoE checkpoints, hybrid-attention layer
counts (`full_attn_every_n_layers`), and FP8/INT4 weight precision from the
quantization config. The other 2026-12-09 hardening changes — the
`--max-tpot-ms` goodput guard, batch-size geometric exploration ladder
(2→4→8→16→32→64), the corrected DFlash adaptive policy boundary (draft kept
at 4 up through concurrency 16), the prefix-cache hot knob, and the
schedule-sensitive speculative-equivalence cache key — are documented in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) appendix B.


The two source papers are
[TKCC (arXiv:2611.14681)](https://arxiv.org/abs/2611.14681) and
[InfraRSI (arXiv:2611.11558)](https://arxiv.org/abs/2611.11558); exact table
values used for calibration are quoted in
[docs/PAPER_NOTES.md](docs/PAPER_NOTES.md).

```bibtex
@article{infrarsi2026,
  title  = {InfraRSI: Harnessing Recursive Self-Improvement for Training Infrastructure},
  author = {InfraRSI Team and Tian, Yuchuan and Mei, Haocheng and Yuan, Ye and Xu, Chao and Li, Boxun and Dai, Guohao and Han, Kai and Chen, Allen and Wang, Yunhe and Wang, Yu},
  journal= {arXiv preprint arXiv:2611.11558},
  year   = {2026}
}
@article{tkcc2026,
  title  = {Together Compiler: Continual Compilation for AI Inference},
  author = {Abhyankar, Reyna and Lim, Dylan and Wadsworth, Drew and others},
  journal= {arXiv preprint arXiv:2611.14681},
  year   = {2026}
}
```

## License

MIT for EvoServe. No source code from the paper authors or from
[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)
(Apache-2.0) is copied here; everything is implemented from the papers'
equations and tables.
