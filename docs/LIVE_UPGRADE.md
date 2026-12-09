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
| **2 WEIGHT_SWAP** | same geometry, new checkpoint | `pause(keep)` → `reload_weights` → `resume` | queued, not dropped |
| **3 BLUE_GREEN** | new geometry, new model family, launch-time flag | warm a second replica, flip the proxy | overlapped |
| **4 RESTART_ONLY** | quantisation or dtype change | refused | full |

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

`POST /pause?mode=keep&clear_cache=false` freezes the scheduler and **keeps
accepting requests into the queue**. The three modes differ:

| mode | in-flight requests | new requests |
| :--- | :--- | :--- |
| `abort` (default) | killed | 503 |
| `wait` | finish | 503 |
| `keep` | frozen, resumed later | accepted and queued |

`keep` is what makes the window invisible to a client other than added latency.
`clear_cache=false` preserves the prefix cache and the running requests' KV
blocks; with `clear_cache=true` the running requests are preempted and
recomputed on resume.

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

`/collective_rpc` only accepts **string** `args`/`kwargs` — it is a generic dev
route, not a typed API. `weights_path` is therefore passed as a string and
`reload_weights` is reached with all other arguments defaulted. That constraint
is why the planner only offers `weights_path` here.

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

The runner resumes in a `finally` block. A failing reload must never leave the
queue frozen — that would turn a failed upgrade into a permanent outage, which
is worse than serving the old weights.

## How the planner decides "same model"

Folder names are not evidence. `model_family()` hashes the geometry fields in
`config.json`:

```
architectures, model_type, hidden_size, intermediate_size,
num_hidden_layers, num_attention_heads, num_key_value_heads,
head_dim, vocab_size, torch_dtype, tie_word_embeddings, quant
```

Two RL checkpoints named `sft-step-100` and `sft-step-200` are the same family
and take rung 2. Two checkpoints with different `num_hidden_layers` are not,
even if the folders are named `v2` and `v3`, and take rung 3. A repo id with no
`config.json` falls back to the name with a trailing version tag stripped.

## Blue/green

For rung 3 the new replica is started, polled on `/health`, warmed with one real
request (paying first-touch compile cost), then the proxy flips. The old
replica is retired **only after the proxy reports no in-flight requests**, so a
long generation started before the flip is not truncated. In production the
same job belongs to an ingress or a Service selector; `BlueGreenProxy` exists so
the behaviour is testable without one.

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

Three guards, each of which exists because the naive version fails:

- **Readiness.** A directory is adopted only when it has a readable weight index
  (or a `.ready` marker) and `.incomplete` is absent. A bare shard is how a
  writer starts, so it is not evidence of a finished checkpoint.
- **Settling.** The newest mtime inside the directory must be unchanged for
  `--settle-polls` polls. This stops the watcher from reading a file that is
  still being written.
- **Verify, then adopt.** After the reload it issues one real completion. If
  that fails, it reloads the previous checkpoint and parks the bad directory
  until its mtime changes. The queue is never left serving unknown weights, and
  a broken checkpoint costs one stall rather than one stall per poll.

What it deliberately does **not** do: geometry changes. A checkpoint whose
config fingerprint differs is reported as `BLUE_GREEN` and skipped — a watcher
that silently reshapes the engine is a watcher that silently serves garbage.

## What this is not

- **Not a free lunch on rung 4.** Quantisation changes the storage layout of
  every parameter; the module tree and its graphs are invalid. The planner says
  so instead of corrupting output.
- **Not zero-downtime for geometry changes.** Rung 3 overlaps, it does not
  eliminate. The new replica still needs a full startup before it can take
  traffic; what disappears is the gap where *nothing* serves.
- **Not a replacement for a real load balancer.** The bundled proxy is for
  single-host validation and tests.
- **Not yet verified for tensor-parallel reload.** With TP > 1 the RPC fans out
  to every worker, but each rank must find the same checkpoint on its own
  filesystem view. Validate that before using rung 2 on multi-GPU.

## Measured on the test cluster

See `results/live-upgrade/` for the receipt from a real 7B server on one L20:
the server is started once, warmed, paused, reloaded from a second checkpoint
directory with identical geometry, resumed, and asked a new question. The
numbers recorded there are wall-clock measurements, not estimates.

## Where RSInfer and SpecPilot fit

| Source | Borrowed | Not borrowed |
| :--- | :--- | :--- |
| **RSInfer** | state/logic split; the idea that a change set is *derived* into the minimal reload plus a graph decision; drain only when the graphs are invalid | its microkernel and 34 logic units — vLLM's engine is not re-architected here |
| **SpecPilot** | the principle that an accelerated configuration must be verified token-for-token against the stock path before it is kept | its SGLang runtime and kernel-tuning agents |

SpecPilot's token-forcing gate is the natural next check for rung 2: reload a
checkpoint, then compare greedy output against the pre-reload server. That is a
correctness gate for the weight swap, and it belongs in the same receipt.
