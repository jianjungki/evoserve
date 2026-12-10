# Live upgrade: changing the model without stopping it

The requirement is simple to state and hard to satisfy: **the forward pass must
be replaceable while the engine keeps serving.** A restart drops the queue,
re-runs startup, recaptures CUDA graphs, and re-warms the KV cache. At 27B that
is minutes, not milliseconds.

EvoServe splits the process the way
[RSInfer](https://github.com/open-agent-infra/RSInfer) splits its microkernel,
then maps each layer onto the cheapest mechanism a stock `vllm serve` process
actually exposes. Nothing below is a mock: the routes, the RPC, and the
signatures were read out of the vLLM build running in this cluster
(`0.35.0rc1.dev133+gf0f2effc1`).

## The split

| Layer | Contents | Cost to rebuild | Survives |
| :--- | :--- | :--- | :--- |
| **State** | weight tensors, tokenizer, KV-cache allocator, CUDA graphs, NCCL groups | minutes | every rung except a restart |
| **Logic** | scheduler limits, sampling config, speculative policy, frontend | seconds | rung 1 |

RSInfer's insight is that most changes touch only the logic layer, and that the
state layer is what makes a restart expensive. The table below is the same
insight expressed as five rungs.

## The rungs

| Rung | Change | Mechanism | Traffic effect |
| :--- | :--- | :--- | :--- |
| **0 NOOP** | nothing differs | — | none |
| **1 HOT_KNOB** | `max_num_seqs`, `max_num_batched_tokens` | rebind the in-process scheduler | none |
| **2 WEIGHT_SWAP** | exact local model config and launch settings match | `pause(keep, clear_cache=true)` → `reload_weights` → `resume` | queued; KV may be recomputed |
| **3 BLUE_GREEN** | config is missing/different, or a launch flag changed | new process; no traffic cutover in the stock CLI | existing endpoint untouched |
| **4 RESTART_ONLY** | engine cannot absorb the change and no router is configured | return an operator-readable error | none claimed |

`Rung.needs_drain` and `Rung.needs_new_process` are properties, so a caller
cannot pick a rung by name and then forget what it implies.

### Why rung 1 needs the in-process engine

A stock `vllm serve` reads `--max-num-seqs` once during argument parsing. There
is no route to rebind it, so `plan_upgrade(..., remote=True)` correctly reports
BLUE_GREEN. Only when EvoServe owns the engine object
(`plan_upgrade(..., remote=False)`) is rung 1 real. Claiming otherwise would be
the classic hot-reload failure: the tool says "applied", the server is still
running the old limit.

### Why rung 2 is a delay and not an outage

`POST /pause?mode=keep&clear_cache=true` freezes the scheduler and keeps
accepting requests into the queue. vLLM documents `clear_cache` as deprecated;
in this build `true` preempts active requests and clears prefix/KV state. They
resume by recomputing. The three modes differ:

| mode | in-flight requests | new requests |
| :--- | :--- | :--- |
| `abort` (default) | killed | 503 |
| `wait` | finish | 503 |
| `keep` | frozen, resumed later | accepted and queued |

`keep` prevents arrivals from being rejected solely because the scheduler is
paused. It does **not** provide lock-free decoding. With `clear_cache=true`,
in-flight streams can pause while KV is recomputed. Reusing old KV after
changing model weights would be incorrect, so keep-cache mode is deliberately
not offered here.

### What the reload actually does

`POST /collective_rpc` with `{"method": "reload_weights", "kwargs":
{"weights_path": "..."}}` reaches `GPUWorker.reload_weights`, which:

1. takes the model loader's `get_all_weights()` and writes tensors **in place**
   into the existing parameters — the `nn.Module` tree is not rebuilt;
2. borrows KV-cache memory when the free segment cannot hold the largest layer
   (the image has extensible KV cache; reclaiming only happens when the cache
   holds nothing worth keeping);
3. runs **inside the existing CUDA graphs**, because the shapes and the
   addresses did not change.

Step 3 is the whole point. A weight swap costs a disk read plus a copy, not a
graph capture. At 7B on JuiceFS the read dominates; at 27B it dominates more.

`/collective_rpc` accepts **string** `args`/`kwargs`; `weights_path` is passed as
a string. The watcher persists intent before changing weights, records vLLM's
weight-version marker, and on a process restart probes live output and restores
the last-known-good checkpoint if an upgrade was interrupted. Never expose
these dev-only routes to an untrusted network: vLLM warns they are not secure
against arbitrary code execution.

## Executing a plan

```bash
evoserve upgrade \
  --current-model  /models/Qwen3.8-27B-FP8-v2 \
  --proposed-model /models/Qwen3.8-27B-FP8-v3 \
  --server http://127.0.0.1:8000 \
  --weights-path /models/Qwen3.8-27B-FP8-v3 \
  --weight-version 3 \
  --apply
```

Without `--apply` it prints the plan and does nothing. The result records
`pause_s`, `reload_s`, `resume_s`, and `drain_s` (`pause + reload`) so the
window is a number, not a claim.

The runner resumes after a verified commit or verified rollback. It does not
blindly serve unknown weights after a failed restore; it records durable
`degraded` state and halts for operator recovery.

## How the planner decides "same model"

Folder names are not evidence. `model_family()` hashes the canonical local
`config.json`, including nested model and quantization settings:

```
architectures, model_type, hidden_size, intermediate_size,
num_hidden_layers, num_attention_heads, num_key_value_heads,
head_dim, vocab_size, torch_dtype, tie_word_embeddings, quant
```

Two RL checkpoints take rung 2 only when their complete local configs and
launch settings are identical. Otherwise they take rung 3, even if the folder
names have a shared suffix. A repository ID without a local config is not
evidence of compatibility and takes rung 3.

## Blue/green

There is no deployable rung-3 traffic cutover in this CLI. The local example
proxy does not survive a process restart, switch clients already connected to
another pod, or constitute a Kubernetes ingress. Production use needs a
persistent router, readiness probes, traffic drain, GPU headroom for two
replicas, and an explicit rollout/recovery controller. The CLI fails closed
rather than reporting a local proxy as a production switch.

## Continuous adoption (`evoserve watch`)

An upgrade you have to trigger by hand is still a maintenance window someone
has to schedule. `evoserve watch` removes the human from the loop: it polls a
checkpoint directory and reloads each complete, same-geometry checkpoint into
the running server.

```bash
evoserve watch \
  --checkpoints /models/rl-checkpoints \
  --current-model /models/rl-checkpoints/step-0100 \
  --server http://127.0.0.1:8000 \
  --served-model-name qwen27b \
  --poll 30 --out results/live-upgrade/watch.json
```

The watcher uses durable guards because the naive version fails:

- **Readiness.** A directory is adopted only when each shard named by a valid
  safetensors index exists and is non-empty, or a `.ready` marker accompanies
  a non-empty shard. `.incomplete` always wins. This is not full tensor/checksum
  verification.
- **Settling.** The newest mtime inside the directory must be unchanged for
  `--settle-polls` polls. This stops the watcher from reading a file that is
  still being written.
- **Serve check and rollback.** It captures deterministic token IDs before and
  after the reload. New checkpoints may change output, so generation is a
  liveness check, not a model-quality score. A failed generation reloads the
  prior checkpoint and confirms its token IDs; failed rollback persists
  `degraded` state and stops for operator recovery.
- **Durable intent and recovery.** An OS file lock releases automatically when
  the process exits. Intent, pending version and the pre-upgrade probe are
  persisted before mutating weights. A restarted watcher verifies the active
  weight-version marker, rolls back an interrupted candidate and parks rejected
  revisions. Its state volume must persist and be writable by the service user.

What it deliberately does **not** do: geometry changes, automatic traffic
switches, or model quality grading. Incompatible checkpoints are rejected; the
serving process still needs supervised access to vLLM's dev RPC endpoints.

## What this is not

- **Not a free lunch for quantisation/dtype changes.** They change parameter
  storage layout; the loaded module and graphs are invalid. They require a new
  process, and uninterrupted service additionally requires enough capacity for
  blue/green overlap.
- **Not zero-downtime for geometry changes.** This code does not move production
  traffic without a persistent Kubernetes/router integration.
- **Not a replacement for a real load balancer.** The bundled proxy is for
  single-host validation and tests.
- **Not yet verified for tensor-parallel reload.** The changed-weight test uses
  bf16 weights on one L20. TP, quantized weights, and remote/object-store
  checkpoints require separate validation.

## Measured on the test cluster

See `results/live-reload-9b/9b-live-reload-smoke.json` for the real 9B bf16
changed-weight test on one L20. The API-server and engine-core PIDs survive the
rollout; a changed lm-head produces different output; an intentionally rejected
candidate restores the previous output; and all 512 tokens of a streamed
request arrive. Safe cache clearing reports a 3.405 s watcher drain. A 4.47 s
upgrade overlaps the 14.91 s stream; added latency is not compared against a
no-update control. This is not lock-free service; decoding may pause and
recompute. Server startup takes 84.2 s and is not comparable to drain time.

The watcher has one model owner and a file lock shared by processes that see
the same state file; it is not a cluster-wide Lease. An atomic file write and a
GPU RPC are not one distributed transaction. If a crash leaves the live
weights and durable marker inconsistent, recovery fails closed. Do not run
cross-node watchers without a shared Lease, durable shared state, and an
authoritative server-side model version. vLLM's dev endpoints expose weight
update controls and must remain on trusted, private networks.

## Where RSInfer and SpecPilot fit

| Source | Borrowed | Not borrowed |
| :--- | :--- | :--- |
| **RSInfer** | state/logic split; the idea that a change set is *derived* into the minimal reload plus a graph decision; drain only when the graphs are invalid | its microkernel and 34 logic units — vLLM's engine is not re-architected here |
| **SpecPilot** | serving campaigns compare exact greedy token IDs for speculative candidates against the same launch without speculation, including concurrent batches | its SGLang runtime, token-forcing decoding algorithm, and kernel-tuning agents |

Model checkpoint updates are **not** required to match old model token IDs:
the model itself is changing. Pre/post probes only prove the new weights can
serve; quality changes need a separate fixed acceptance set or model-update
evaluator. Speculative decoding changes execution for the same target model,
so token parity is the appropriate promotion check.

## swap_model_in_place

`swap_model_in_place` wraps the full plan → pre-probe → reload → validate →
post-probe cycle in a single call.

```python
from evoserve.serving.upgrade_runner import swap_model_in_place, WeightSwapError

result = swap_model_in_place(
    "http://127.0.0.1:8000",
    current_model="/models/step-0100",
    proposed_model="/models/step-0101",
    weight_version="1",           # stored in vLLM's weight-version marker
    validation_tokens=24,         # greedy tokens to compare pre/post
    require_output_stable=False,  # True → treat output change as failure
)
# result keys: strategy, plan, in_place, pre_token_ids, post_token_ids,
#              output_changed
```

**`require_output_stable`** is for hotfixes where the weights should be
semantically equivalent (bug fix, re-quantised shard). Set it `False` for RL
checkpoint promotion, where the model is *intended* to change. When `True` and
the post-reload probe differs from the pre-probe, `apply_in_place` reloads
the previous checkpoint before resuming and raises `WeightSwapError` with
`restored=True`.

**Rollback guarantee.** The pre-probe token IDs are captured before the
scheduler is paused. After a failed `validate` callback, `apply_in_place`
calls `reload_weights` back to `current_model` and runs `verify_rollback`,
which re-probes and asserts identity with the pre-probe. A `WeightSwapError`
with `restored=False` means the rollback reload itself failed and the server
is in an uncertain state; the watcher will mark `degraded` and halt for
operator recovery.

**Rung guard.** If the planner classifies the change as anything other than
`WEIGHT_SWAP` (geometry difference, missing config, launch-flag mismatch),
`swap_model_in_place` raises `UpgradeError` immediately without touching the
server. Use `plan_upgrade` first when in doubt:

```python
from evoserve.serving.upgrade import plan_upgrade, Rung
plan = plan_upgrade({}, {}, current_model="...", proposed_model="...")
if plan.rung is Rung.WEIGHT_SWAP:
    swap_model_in_place(url, ...)
```

## TP2 hot-swap on 2×L20 (Qwen3.8-27B-FP8)

`deploy/live-swap-27b-tp2.yaml` runs `deploy/tools/validate_weight_swap_tp2.py`
as a one-shot K8s Job on two L20 cards (HaMi scheduler, 44 GiB each).

```bash
kubectl apply -f deploy/live-swap-27b-tp2.yaml
kubectl -n ai-services logs -f job/evoserve-live-swap-27b-tp2
kubectl -n ai-services cp \
  $(kubectl -n ai-services get pod -l job-name=evoserve-live-swap-27b-tp2 \
      -o jsonpath='{.items[0].metadata.name}'):/work/results/live-swap-27b-tp2/swap.json \
  results/live-swap-27b-tp2/swap.json
```

The script exercises the following sequence:

1. **Stage** three checkpoints under `/work/results/live-swap-27b-tp2/`.
   `step-0100` symlinks the original FP8 shards; `step-0101` and `step-0102`
   are identical copies with `lm_head.weight` data zeroed. The shared model
   PVC stays read-only throughout.
2. **Start** `vllm serve` in TP2 dev-mode on `step-0100`
   (`--tensor-parallel-size 2`, `--max-model-len 8192`,
   `--gpu-memory-utilization 0.90`).
3. **Rollback path**: `apply_in_place` loads `step-0101`, the `validate`
   callback intentionally rejects, and the runner reloads `step-0100`.
   Pre-probe and post-rollback token IDs must match.
4. **Forward swap**: `swap_model_in_place` promotes `step-0101`.
   `output_changed` must be `True` (zeroed `lm_head` produces different
   greedy tokens for every prompt).
5. **Concurrent stream test**: a 512-token streaming completion runs while
   the watcher adopts `step-0102`. The stream must deliver all 512 tokens
   across the cutover.
6. **PID stability**: API-server and engine-core PIDs must be identical
   before and after both swaps.

Results are written to `/work/results/live-swap-27b-tp2/swap.json`.

**TP2-specific constraints.** `reload_weights` via `/collective_rpc` reaches
both ranks through vLLM's existing collective-RPC fan-out; each rank writes
its tensor slice in place. CUDA graphs are not recaptured. The lm_head
modification exercises the final projection, which appears in every forward
pass and is split across ranks along the vocabulary dimension in TP2.
Reload time will be higher than single-GPU because both ranks read from the
same JuiceFS volume; contention on the network storage path dominates.

This test does **not** establish TP2 correctness for mid-sequence KV state,
quantisation-dtype changes, or dynamic-rank resharding. Those require
separate validation.
