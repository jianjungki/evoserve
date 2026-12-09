# DFlash2 batch-adaptive policy sweep

![Throughput and per-token latency by client concurrency](dflash-policy.png)

Live, uncached vLLM serving measurements on `ai-services/evoserve-dflash` (node190, 2×L20), using image `evoserve:0.1.11`, vLLM `0.35.0rc1.dev133+gf0f2effc1`, Qwen3.8-27B-FP8 and the mounted Qwen3.8-27B-DFlash2 model. The measured commands use 512 random input tokens, 256 output tokens, temperature 0, 4/10/18/34 measured requests, client concurrency 1/4/8/16, three repeats, TP=2, `max_num_seqs=16`, `max_model_len=32768`, and four DFlash tokens. Each client test configured `--num-warmups` equal to its concurrency (1, 4, 8 or 16); those warmup requests appear in `max_concurrent_requests` but are not counted in completed measurements. The adaptive arm uses `[[1,8,4],[9,16,0]]`.

All 36 result JSON files, vLLM benchmark logs, server logs and environment details are retained here. `summary.csv` reports per-arm throughput medians, sample CV, TPOT/TTFT, token acceptance and observed in-flight-request counts. The median and all per-run samples should be used; on a GPU-constrained bench, a large coefficient of variation is evidence that an apparent win does not clear noise.

Client concurrency is not vLLM scheduler batch size: the JSON reports actual `max_concurrent_requests`, which can differ while requests arrive and complete. This sweep does not instrument per-step scheduler batch decisions, so the adaptive policy remains a measured hypothesis, not proof its branches ran at the configured boundaries.
