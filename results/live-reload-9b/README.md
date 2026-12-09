# 9B live-reload cluster smoke test

Reproducible integration check against **Qwen3.5-9B bf16** on node190 using one L20 from the isolated `ai-services/evoserve-debug-2gpu` pod. This test does not touch the other 9B deployment or the shared read-only model volume.

`9b-live-reload-smoke.json` records an in-place `reload_weights` swap of `lm_head.weight`: the test fixture copies the referenced safetensors shard into a separate writable temporary checkpoint and zeros the selected tensor's data, leaving its header, config, architecture and tensor shapes intact. The update produces a different greedy response, while the rejection path restores the original token IDs and text. The DFlash model and other L20 remained available in a separate pod.

The checkpoint watcher receives checkpoint 101 while a client is streaming a single 512-token completion. `clear_cache=true` deliberately exercises vLLM's documented preemption/recompute path for `mode=keep`; the stream completes with all 512 tokens across the cutover. The engine-core PID and API-server PID are unchanged; a second watcher instance verifies that live weight-version metadata agrees with the adopted checkpoint. The atomic watcher ledger records the pause/reload/resume interval as **3.405 seconds**. The client stream runs for **14.91 seconds** total, and the 4.47-second update happens during that stream; its added latency is not measured against a no-update control here.

This validates one process on one GPU, same-config bf16 weights, and the dev-only vLLM API routes. It does **not** establish lock-free service, zero added latency, general checkpoint quality, multi-rank/TP weight reload, online scheduler rebinding, quantization/dtype changes, or an operable blue/green cutover. Launch/config changes need a separate replica; a production deployment still needs a network router and an operator recovery policy.

Re-run inside a GPU test pod with the current sources available at `/opt/evoserve/src`:

```bash
export PATH=/opt/vllm/bin:$PATH PYTHONPATH=/opt/evoserve/src CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
python deploy/tools/validate_live_reload.py --model /models/qwen35-9b --out /work/results/live-reload-9b
```
