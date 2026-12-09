# Deploying EvoServe on Kubernetes

This directory runs one **real** RISE campaign: `vllm serve` loads the model,
`vllm bench serve` measures it, and EvoServe promotes a candidate only when a
repeated median gain clears the noise gate and a fresh-process retest agrees.
Nothing in this path is simulated.

## What is here

| File | Purpose |
| :--- | :--- |
| `Dockerfile` | Builds the campaign image on top of the cluster's runnable vLLM wheel |
| `run-evolve.sh` | In-pod entrypoint: signed baseline, then the evolve loop |
| `k8s.yaml` | `evoserve-evolve` Job (1 L20) + results PVC |
| `model-copy.yaml` | Stages the 9B weights from node01's RWO PVC onto shared JuiceFS |
| `debug-pod.yaml` | GPU-less pod that mounts `/work` to read results after a Job exits |
| `tools/normalize.sh` | Strips CRLF from the shell scripts before they run |
| `tools/build_image.sh`, `tools/push_image.sh` | Build/push to `test-harbor.vzoom.com` |
| `tools/harbor_setup.sh` | Restores the WSL route + `/etc/hosts` entry and logs in |
| `tools/show_campaign.py` | Human-readable summary of `evolve_campaign.json` |
| `tools/plot_campaign.py` | Plots throughput/latency/Pareto panels from `evolve`, `serve`, or both |
| `tools/promote_baseline.py` | Re-roots the next round on a promoted receipt |
| `proposals-27b.json` | Hand-written 27B candidates (batching, MTP, CUDA Graph) |
| `candidates-27b-r2.json` | Round-2 `serve --candidate-json` combinations |
| `live-upgrade-test.sh` | One real `pause → reload_weights → resume` on a 7B server |
| `watch-upgrade-test.sh` | Publishes a new checkpoint and checks the watcher adopts it |
| `bench_dflash_policy.sh` | Reproduces the plain, DFlash4, and adaptive-policy 2×L20 sweep |
| `tools/plot_dflash_policy.py` | Plots the archived 27B throughput and TPOT medians |
| `tools/validate_live_reload.py` | Single-L20 Qwen3.5-9B changed-weight, rollback, and streaming integration check |

## 1. Build and push the image

The outer shell here is PowerShell; Docker runs in WSL.

```powershell
# Normalize line endings first: apply_patch writes CRLF on this mounted drive,
# and a CRLF shebang fails inside Linux.
wsl -e bash /mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro/deploy/tools/normalize.sh

wsl -e bash /mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro/deploy/tools/harbor_setup.sh
wsl -e bash /mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro/deploy/tools/build_image.sh
wsl -e bash /mnt/c/Users/Administrator/Documents/Codex/2026-12-07/bang/tkcc-infrarsi-repro/deploy/tools/push_image.sh
```

Credentials are read from `~/.evoserve_deploy_env` in WSL (`SUDO_PASS`,
`HARBOR_USER`, `HARBOR_PASS`), so no password is committed to the repo.
The image tag is the `VERSION` default in `build_image.sh` / `push_image.sh`
(`0.1.15`); change both defaults and the deployment manifests together.

## 2. Why this base image

`FROM jianjungki/vllm:dsv41-flash-1017-b1517064a` is vLLM
`0.35.0rc1.dev133+gf0f2effc1` / torch `2.14.0+cu132` / CUDA 13.2, which matches
the node driver and registers `Qwen3_5ForConditionalGeneration` (the hybrid
GDN + full-attention 9B model). The stock upstream image does not load it.

Two defects in that base have to be repaired in the Dockerfile:

- the venv ships without `pip`; use `pip --python /opt/vllm/bin/python`.
- FlashInfer JIT-links sampling kernels against `-L<nvidia/cu13>/lib64` but the
  wheel only ships `lib/`. Without the `lib64` symlink and an unversioned
  `libcudart.so`, `vllm serve` dies during engine init.

## 3. Stage the model

`model-copy.yaml` stages the 9B weights from `ai-services/qwen35-9b-models`
(RWO, pinned to `k8s-node01`) onto `ai-services/evoserve-juicefs` (RWX
JuiceFS) under `models/qwen35-9b`, giving the in-pod path `/models/qwen35-9b`.
The 27B campaign instead uses `models/default/Qwen3.8-27B-FP8`, which was
already on that volume.

The 27B directory is **not self-contained**: its 66 `layers-N.safetensors`
files are absolute symlinks into `/mnt/jfs/juicefs-bucket/repos/f9/cd/...`. The
PVC therefore has to be mounted **twice** — its root at `/mnt/jfs` so the links
resolve, and `subPath: models` at `/models` for the readable path. Mounting only
`/models` leaves every shard dangling, which is why the Job, the debug pod and
the smoke test all carry both mounts.

The campaign runs on **node190** (40× L20, 46 GiB each). The 24 GiB 4090 on
`k8s-node01` cannot hold a 9B bf16 model plus KV cache, and node01's one
schedulable GPU is already held by the live `qwen35-9b` deployment.

HAMI admits by vGPU memory, so a GPU request that omits `nvidia.com/gpumem`
fails with `CardInsufficientMemory`. The Job requests
`gpumem: "44000"` and `gpucores: "100"` alongside `gpu: "1"`.

## 4. Run a campaign

```powershell
kubectl delete job evoserve-evolve -n ai-services --ignore-not-found
kubectl apply -f deploy/k8s.yaml
kubectl get pod -n ai-services -l app=evoserve -w
```

`run-evolve.sh` pins a 16-prompt / 512-in / 64-out workload, two repeats per
candidate, and up to four candidates. On an L20 the baseline takes ~8 minutes
(weight load from JuiceFS plus the first FlashInfer JIT); each candidate then
takes 2–3 minutes and the final retest another pair of runs.

The Job writes into `/work/results/evolve-NNN`:

- `baseline.json` — signed baseline receipt and its verification;
- `logs/<attempt>.log` — the full `vllm serve` log for every attempt;
- `evolve_campaign.json` — candidates, receipts, decisions, final retest.

## 5. Read the result

A completed pod cannot be `exec`'d, so use the debug pod that mounts `/work`:

```powershell
kubectl apply -f deploy/debug-pod.yaml
kubectl exec -n ai-services evoserve-debug -- \
  /opt/vllm/bin/python /opt/evoserve/deploy/tools/show_campaign.py \
  /work/results/evolve-004/evolve_campaign.json
```

Or copy the JSON out and run the same script locally:

```powershell
kubectl cp ai-services/evoserve-debug:/work/results/evolve-004/evolve_campaign.json `
  results/k8s-evolve-004/evolve_campaign.json
.\.venv\Scripts\python.exe deploy\tools\show_campaign.py results\k8s-evolve-004\evolve_campaign.json
```

## 6. How a promotion is decided

A candidate is promoted only when all of the following hold:

1. the baseline passed every always-on invariant;
2. each repeat of the candidate is verified;
3. the **median** over repeats beats `max(min_relative_gain, run_spread_cv)`;
4. the gain is in throughput *or* TPOT, and neither the median TTFT nor the
   median TPOT regresses past `max_ttft_regression`;
5. a fresh process reproduces the gain on the final retest.

Scoring only TPOT silently rejects batching: doubling `max_num_seqs` roughly
doubles aggregate throughput while per-request TPOT moves a few percent. The
decision therefore promotes on `max(tpot_gain, throughput_gain)` and records
which objective moved.

## 7. Choosing vLLM vs. vLLM-Omni

This campaign uses upstream **vLLM**. It is the right engine for text LLMs and
for the 9B hybrid-attention model, and every number here comes from its own
benchmark. **vLLM-Omni** is an extension for multi-stage image/video/audio
models, not a faster general replacement; a text benchmark cannot validate its
multimodal output quality, so `evolve` refuses Omni models rather than promote
one on a text-only gate. See [../docs/VLLM_BACKEND.md](../docs/VLLM_BACKEND.md).

## 8. Live upgrade on the cluster

Both scripts assume a GPU pod with `/work` and `/models` mounted (the
`evoserve-dflash` pod is enough) and run from inside it:

```bash
bash /tmp/live-upgrade-test.sh    # single swap, prints drain_s
bash /tmp/watch-upgrade-test.sh   # continuous adoption of step-0101
```

The image has no `curl`; both scripts use `/opt/vllm/bin/python` for every HTTP
call. Results land in `/work/results/live-upgrade/`, and the two JSON receipts
are what `deploy/tools/plot_upgrade.py` plots.

`VLLM_SERVER_DEV_MODE=1` is mandatory. Without it the RL and dev routers are not
mounted, `/pause` and `/collective_rpc` return 404, and the only remaining
option is a restart.

The actual Qwen3.5-9B one-L20 test is archived in
`../results/live-reload-9b/`; its 3.405-second safe weight swap changes the
output, while rejection restores the original output. It is not lock-free: with
`mode=keep&clear_cache=true`, active requests may pause and recompute. The
test image tag for this rollout is `0.1.15`.

The 2×L20 DFlash2 baseline, fixed-K=4, and dynamic `[[1,8,4],[9,16,0]]` runs
are retained in `../results/dflash-policy-20261209/`; regenerate the plot with:

```powershell
.\.venv\Scripts\python.exe deploy\tools\plot_dflash_policy.py results\dflash-policy-20261209
```
