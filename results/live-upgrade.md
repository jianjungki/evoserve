# Live upgrade receipts

Every number on this page is wall-clock time measured on the test cluster
(2 × L20, `evoserve:0.1.11`, vLLM `0.35.0rc1.dev133+gf0f2effc1`), not an
estimate. The server was started **once**; nothing below restarts it.

## Setup

| item | value |
| :--- | :--- |
| model | Qwen2.5-7B-Instruct (28 layers, bf16) |
| server | `vllm serve`, `--max-model-len 8192 --max-num-seqs 8`, `VLLM_SERVER_DEV_MODE=1` |
| "new" checkpoint | `/draft/qwen25-7b-v2`, identical config, tensors symlinked |
| process | PID 26742 before and after every swap |

The second checkpoint has the same geometry on purpose: that is the case
`reload_weights` can absorb. A different geometry is a blue/green rollout, and
that is reported as such rather than silently forced through this path.

## Single swap

```
pause          0.048 s
reload         2.786 s   ("Reloading and processing weights took 2.77 seconds")
resume         0.004 s
total stall    2.834 s
```

![Drain window](live-upgrade-drain.png)

The cold start of this same 7B server took about 252 s (of which ~135 s was
reading 14 GiB from JuiceFS). A swap is therefore **~1.1% of a restart**, and
the queue is held rather than dropped.

### The queue is held, not rejected

With `pause?mode=keep`, a request submitted while the server is paused is
accepted and queued. Under test it was still unanswered 6 s into the pause and
returned normally 6.17 s after `/resume`. `mode=abort` (the API default) would
have returned 503; `mode=wait` would have refused new work. Only `keep` gives
the "slow, never failed" behaviour.

### The engine really did not restart

- Same PID 26742 throughout.
- `weight_info` advanced to version `2`.
- `/is_paused` returned `false` after resume.
- Two greedy completions after the reload were byte-identical to each other,
  and the server kept answering new prompts.

## Continuous adoption

The watcher was pointed at `/work/ckpts` with `step-0100` live. A simulated
trainer then published `step-0101` (same geometry, `.ready` marker). The
watcher adopted it once:

```
step-0101  WEIGHT_SWAP  applied=true  drain=2.815 s
```

![Upgrade ladder](live-upgrade-ladder.png)

The first run of this test exposed a real defect worth recording: because the
checkpoint directory still contained the adopted step, the watcher alternated
between `step-0100` and `step-0101`, paying a stall on every poll. The fix is
monotonic adoption — a checkpoint name is adopted only if it sorts after the
current one — plus adopting only the newest ready checkpoint per poll. The
regression test is `test_watcher_never_moves_backwards`.

## What the numbers do and do not say

- **Measured:** the swap window on a 7B model with warm page cache on one GPU.
- **Not measured:** a 27B swap, a multi-GPU (TP > 1) swap, or a cold-cache swap.
  At 27B the read dominates and the window grows; that is the next experiment,
  not a claim in this table.
- **Not claimed:** that the reload is numerically free of risk. The watcher
  issues a real completion before adopting, but a token-for-token comparison
  against the pre-reload server is still open work.
