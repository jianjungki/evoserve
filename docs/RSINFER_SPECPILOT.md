# RSInfer and SpecPilot: what is worth borrowing

Both projects are adjacent to EvoServe but solve different halves of the same
problem. RSInfer asks *how do you change a serving engine while it runs*;
SpecPilot asks *how do you know an accelerated path is still correct*. EvoServe
needs both answers, and copies neither implementation.

## [RSInfer](https://github.com/open-agent-infra/RSInfer)

RSInfer's structure, as documented in its repository and in arXiv 2612.05815:

```
engine/framework.toml      microkernel (~10k LoC)
  10 State Units           weights, HBM pools, NCCL comms, ledgers
  34 Logic Units           models, layers, kernels, schedulers, frontends
  6 edge types             data / call / state / derive / ctrl / decl
  3 binding modes          Live / By-Address / By-Value
  7-rung Action Ladder     cheapest sound apply for a given change set
```

Its reported numbers: a config toggle applies in 1.00 s (71–98× faster than a
restart), a policy or scheduler edit in 1.41–1.54 s (45–69×), and a full weight
swap in 26.6 s (parity with a restart). It reports 95 live applies and zero
restarts across 6 hours on DS-V4.1. The commit/rollback protocol is modelled in
TLA+.

The important claim is not the constant factor on a weight swap — a weight swap
still costs a weight swap. It is that **most changes are not weight swaps**, and
those changes should never pay startup cost. That is exactly the split EvoServe
implements in `serving/upgrade.py`, collapsed onto what a stock vLLM process can
actually do:

| RSInfer | EvoServe |
| :--- | :--- |
| State Units survive reload | weights, tokenizer, CUDA graphs and KV allocator stay in the process |
| Logic Units reload in seconds | scheduler knob rebind (rung 1) or new replica (rung 3) |
| `core.deps` derives the minimal safe change set | `plan_upgrade()` diffs knobs and checkpoint geometry |
| ladder decides *whether to drain* | `Rung.needs_drain` / `needs_new_process` |
| full weight swap ≈ restart cost | rung 2 is a disk read + in-place copy, no graph capture |

What EvoServe deliberately does **not** do is re-architect vLLM into a
microkernel. Replacing a 10k-LoC engine core is a research project; the live
upgrade path here works with the routes vLLM already ships, and is honest about
the rungs it cannot cross.

## [SpecPilot](https://github.com/StargazerX0/SpecPilot)

SpecPilot (arXiv 2611.02501) is an SGLang-based system for self-improving
speculative decoding. Three mechanisms matter here:

1. **Cost model → gap discovery.** It predicts where the current draft path
   loses and only explores there, instead of blind sweeps.
2. **Token forcing.** Every generated token is checked against the stock path.
   An accelerated configuration that changes output is rejected, no matter how
   fast it is.
3. **Structured memory.** Validated mechanisms survive across rounds and
   deployments, so later work starts from a known-good base.

EvoServe uses item 2 as a promotion gate for speculative candidates. It starts
the same launch with and without speculation, compares exact greedy token IDs
for fixed prompts at client concurrency 1/4/8/9/16 plus configured schedule
boundaries, and repeats the comparison for the independent final retest. The
diagnostic `--skip-token-equivalence` option keeps speculative candidates
ineligible for promotion. Client concurrency remains only a proxy for vLLM's
internal scheduler batch size; the receipt does not prove which internal
schedule branch each batch took. Item 3 maps to `ExperienceBank` plus signed
per-run receipts.

An explicit 36-run Qwen3.8-27B-FP8 / 2×L20 sweep pinned 512 input tokens, 256
output tokens, and client concurrency 1/4/8/16. Fixed K=4 raised the c=8
median from 201 to 341 tok/s and c=16 from 308 to 414 tok/s. Adaptive K4 at
1–8 / K0 at 9–16 delivered 331 tok/s at c=16 and lost against fixed K=4. This
schedule remains a hypothesis: client concurrency and observed inflight
requests are not vLLM's internal scheduler batch size. All receipts, CVs and
the plot are retained in
[`../results/dflash-policy-20261209`](../results/dflash-policy-20261209/README.md).

SpecPilot's two-level verification (TLV) lets its acceptance threshold exceed
the 16-token draft block (4.65 → 13.08 tokens accepted, 2.24× over stock). That
result is specific to its SGLang runtime and is **not** reproduced here.

## What EvoServe takes from each

| Decision | Source |
| :--- | :--- |
| Separate state from logic before choosing an upgrade mechanism | RSInfer |
| Derive the change set, then pick the cheapest rung | RSInfer |
| Drain only when the live graphs/geometry are invalid | RSInfer |
| Refuse a change the process cannot absorb | RSInfer |
| Verify an accelerated path against the stock path | SpecPilot |
| Keep validated mechanisms across campaigns | SpecPilot (via `ExperienceBank`) |

## What neither project gives you

- A guarantee that a new model checkpoint is as good as the old one. The live
  watcher checks that new weights serve and rolls back if they cannot; model
  quality needs a separate fixed acceptance set or evaluator. Exact token
  parity applies to speculative execution of the same target model.
- Multi-node weight reload. RSInfer's State Units handle this; a stock vLLM
  process requires every rank to see the same checkpoint path.
- Any claim about quantization changes. Both systems treat those as a rebuild.
