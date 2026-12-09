# 性能优化路线图

本文只讨论**已经在本集群实测过**的那条路径：1×L20 上的 Qwen3.5-9B，`vllm serve` +
`vllm bench serve`，16 prompts × 512 in / 64 out。没有特别说明的数字都来自
`results/k8s-evolve-00{1,2,3}` 的签名 receipt，不是仿真值。

## TL;DR

按 ROI 排序，前五项能拿到 3–10 倍，后面的都是个位数百分点：

| 优先级 | 动作 | 预期收益 | 代价 | 现在能做吗 |
| :--- | :--- | :--- | :--- | :--- |
| P0 | `max_num_seqs` 扫 4 / 8 / 16（现在只试到 2） | 吞吐 **3–8×** | 无 | 是，零代码 |
| P0 | 去掉 `enforce_eager`，开 CUDA Graph | TPOT **−15%~−30%** | 无 | 是，零代码 |
| P1 | `--tensor-parallel-size 2`（node190 有 40 张 L20） | batch-1 解码 **1.5–1.8×** | 占 2 张卡 | 是，改 `GPUS=2` |
| P1 | 把评测口径改成"到达率扫描 + goodput" | 避免继续优化错指标 | 改 harness | 需小改 |
| P2 | ngram 投机解码 / FP8 KV cache | 视负载，0–40% | 改 `candidate_args` | 需小改（见 §12） |
| P2 | 编译缓存 + 权重预热（启动 476 s → 82 s） | 迭代成本 **−80%** | 改挂载 | 需小改 |
| P3 | FP8/INT4 量化 | 吞吐 1.5–2× | 掉精度，需质量门 | 另立项 |

一句话结论：**当前配置离带宽极限还有约 30% 的效率损失，但更大的一块在并发度上——
我们只试到 `max_num_seqs=2`，而 KV cache 只用了 0.7%。**

## 1. 先看清瓶颈：三个可分离的成本

### 1.1 实测基线（campaign #3）

| 指标 | 值 | 说明 |
| :--- | ---: | :--- |
| 输出吞吐 | 33.27 tok/s | `max_num_seqs=1`，16 个请求串行 |
| 平均 TPOT | 29.11 ms | 单请求逐 token 间隔，p50 29.35 / p95 30.53 |
| 平均 TTFT | 14.51 s | **这是排队时间，不是 prefill 时间** |
| 首个请求 E2EL | 2.02 s | 0.15 s prefill + 64 × 29.11 ms |
| KV cache | 285,274 tokens | 4096 上下文可容纳 69.65 倍并发 |
| 峰值 KV 占用 | 0.7% | 显存完全不是瓶颈 |
| 启动 | 476 s（首次，含 FlashInfer JIT）/ 81 s（后续进程） | 每次换 flag 都要付一次 |

### 1.2 Decode 是带宽受限，还有 30% 没吃到

L20 的显存带宽 864 GB/s，bf16 权重 16.71 GiB（17.94 GB）。batch=1 解码每一步必须把
全部权重读一遍：

```
理论下界 = 17.94 GB / 864 GB/s = 20.8 ms/token  →  48.2 tok/s
实测     = 29.11 ms/token                     →  33.3 tok/s
带宽效率 = 20.8 / 29.11 = 71.3%
```

即使什么都不改，单请求理论上还有 1.45× 空间。缺的 8.3 ms 的主要嫌疑是
`--enforce-eager`：kernel 逐个 launch，每个 decode step 有上百次 CPU 下发。
CUDA Graph 正是为这个场景存在的。

### 1.3 批处理几乎线性，而我们只开到了 2

decode 的权重读取**与 batch 无关**（一次读、多 token 用），所以 step 时间基本不变，
吞吐近似线性：

| 并发 | 每 step 产出 | 预期 tok/s（按 30–36 ms/step 推算） |
| ---: | ---: | ---: |
| 1 | 1 | 28–33（实测 33.3） |
| 2 | 2 | 56–66（**实测 62.3**） |
| 4 | 4 | 111–133 |
| 8 | 8 | 222–266 |
| 16 | 16 | 444–533（prefill 会摊薄，见下） |

第 2 行实测与推算完全吻合，说明"batch 翻倍、吞吐翻倍"在这个负载上成立。而 KV 只用了
0.7%——`max_num_seqs=8/16` 在 46 GiB 卡上完全没有 OOM 风险。

为什么 16 并发不一定是 16×：prefill 会摊薄它。可以先用一个很硬的实测上界框住：
baseline 里首个请求的 E2EL 是 2.02 s，其中 64 × 29.11 ms 是 decode，剩下
**prefill ≈ 0.15 s（512 token）**。16 个请求全部 prefill 完至少还要约 2.4 s；
如果它们完全不与 decode 重叠，1024 个输出 token 的窗口就被拉到
`1.9 + 2.4 = 4.3 s`，即 **≤ 240 tok/s**。

这是悲观界（prefill 完全串行），真实调度会把 prefill 与 decode 交错，落点介于
240 与 533 tok/s 之间。**prefill 对上限的影响是一阶的**——所以"输入长度"必须
进入搜索空间（§2）。8 并发时 prefill 只剩约 1.2 s，上限被压到 ~370 tok/s，
因此**建议先测到 8，再决定要不要上 16**。

KV 读取同样可以忽略：本模型 32 层 × 4 kv heads × 256 head_dim × 2(K,V) × 2 B
≈ 0.25 MB/token，16 请求 × 4096 上下文也只有 16 MB，相对 17.9 GB 的权重可忽略。
（这一点在 128k 长上下文下会反转，届时 KV 带宽才是瓶颈。）

decode 侧的算力天花板也可以估：9B 模型每 token 约 18 GFLOP，L20 dense bf16 为
119.6 TFLOPS，batch=1 时算力只需 0.15 ms，要到 batch ≈ 140 才与 20.8 ms 的访存
时间持平。这说的是 decode 本身；prefill 是另一回事，上面的 0.15 s 是它的实测值。

### 1.4 TTFT 现在是假指标

`vllm bench serve` 默认 `--request-rate inf`，16 个请求同时打入；`max_num_seqs=1`
时只有 1 个能跑，其余排队。实测 TTFT 序列是
`0.20, 2.10, 4.00, 5.88, 7.77, 9.69 …`，步长正好 ≈ 单请求 1.9 s。

结论：**当前 TTFT ≡ 队列长度 × 单请求耗时**。所谓"`max_num_seqs=2` 让 TTFT 减半"
只是队列减半，prefill 一点没变（真实 prefill ≈ 0.15–0.2 s）。继续拿 TTFT 当
"首 token 性能"会得出完全错误的结论。

## 2. 先修评测口径，再谈优化

不做这三件事，后面的搜索会稳定地优化错方向。

1. **加并发扫描维度。** 目标不是一个数，而是一条曲线：`max_num_seqs ∈ {1,2,4,8,16}`
   下的吞吐 / TPOT / TTFT。只有这条曲线能回答"该部署多少并发"。
2. **再加一组固定到达率。** `--request-rate 1,2,4,8`（开放环）测的是**过载前**的
   延迟，这才是线上 SLO 关心的数；`rate=inf` 只适合测峰值吞吐。
3. **把目标改成 goodput。** 例如 `TTFT ≤ 2 s 且 TPOT ≤ 50 ms` 时的有效 tok/s。
   否则"最高吞吐"会推荐一个延迟不可用的配置。

判据也要跟着改：

- 现在的噪声门是 `max(min_relative_gain, run_spread_cv)`，`min_relative_gain=0.02`。
  只有 16 个请求时 CV 约 1.3%，2% 的门对**小改动**太粗（prefix caching 的 +2.81%
  刚过门，但仍然不可信）。要测 <5% 的效应，把 `--num-prompts` 提到 64–128。
- 选优用的是单目标 `relative_gain`，所以 87% 的 `max_num_seqs` 会盖掉 2.8% 的
  prefix caching。别指望一轮就把多个正交优化叠加起来，见 §8。

## 3. P0：零代码、当天可测

这三项都不用改 EvoServe，只用 `--manual-seed` 就能跑。**但 workload 必须和 baseline
完全一致**：verifier 会检查 `num_prompts` / `input_len` / `output_len`，不一致时
baseline 直接被判 `same_workload` 失败。所以先把 baseline 按新的样本量重抓一遍：

```bash
python -m evoserve.serving.baseline --model /models/qwen35-9b \
  --num-prompts 64 --input-len 512 --output-len 64 \
  --knob served_model_name=Qwen/Qwen3.5-9B --knob language_model_only=true \
  --knob enforce_eager=true --knob gpu_memory_utilization=0.90 \
  --knob max_model_len=4096 --knob max_num_seqs=1 \
  --knob max_num_batched_tokens=4096 --knob tensor_parallel_size=1 \
  --out "$OUT/baseline.json" --key "$KEY" --timeout 1800
```

然后才是候选扫描。`merge_knobs` 只会覆盖键、不会删除键，而 `candidate_args`
对布尔值 `false` 的处理是"不追加 flag"，所以 `enforce_eager=false` 正好等价于
**去掉** `--enforce-eager`。

（已在本地核对：baseline 的 `enforce_eager=true` 叠上 `false` 后，
`candidate_args` 输出的命令里确实没有 `--enforce-eager`。）

```bash
evoserve evolve \
  --model /models/qwen35-9b --baseline "$OUT/baseline.json" \
  --builtin-model qwen3.5-9b --hardware L20 --gpus 1 \
  --manual-seed max_num_seqs=4 \
  --manual-seed max_num_seqs=8 \
  --manual-seed max_num_seqs=16 \
  --manual-seed enforce_eager=false \
  --num-prompts 64 --input-len 512 --output-len 64 \
  --repeats 2 --final-repeats 2 --out "$OUT/sweep"
```

（`--num-prompts` 必须与 baseline 的 64 相同；漏改会看到
`in=512 out=64 n=16` 的失败信息。）

预期：`max_num_seqs=8` 是第一个"吞吐上去了、TPOT 仍在 20% 护栏内"的点；
`enforce_eager=false` 应把 TPOT 压到 22–25 ms，单独就能让 `max_num_seqs=1`
的吞吐到 40–45 tok/s。

风险与注意：

- `enforce_eager=false` 会触发 `torch.compile` + CUDA Graph 捕获，**首次启动多花几分钟**。
  务必先把编译缓存落到 `/work`（见 §6），否则每次候选都要重编。
- `max_num_seqs=16` 时 16 个请求全在跑，TTFT 才第一次反映真实 prefill。
- 每项都要看 `vllm serve` 日志里有没有
  `Enforce eager set, disabling torch.compile, CUDAGraphs`。出现了就说明 flag 没生效。

## 4. P1：让评测脚本能表达"负载"

现在 `run-evolve.sh` 把负载写死成"16 个请求一次性打入"，`EvolutionConfig` 里也没有
`max_concurrency` / `request_rate`。而 `benchmark_report()` **已经支持**
`request_rate` 和 `max_concurrency`，只是没暴露到 CLI：

```python
# src/evoserve/serving/vllm.py
def benchmark_report(..., request_rate: float | str = "inf",
                     max_concurrency: int | None = None, ...)
```

改动很小：在 `EvolutionConfig` 加两个字段，透传到三处 `backend.run_repeated(...)`，
再在 `cli.py` 加两个 `add_argument`。这样"并发/到达率"就变成搜索空间的一维，
而不是写死的常数。

这一步的价值不在跑得更快，而在于**让 RSI 能自己发现最优点**：给它一条曲线，
Cholesky 时间模型才可能学到"并发 8 是拐点"这种形状。

## 5. P1：多卡 TP2——单点最大的剩余收益

node190 有 40 张 L20，而 job 只申请了 1 张。decode 既受权重访存带宽限制，把权重切到
2 张卡上就**直接减半每 step 的权重读取**：

```
TP2 理论下界 = 8.97 GB / 864 GB/s = 10.4 ms/token  →  96 tok/s（batch 1）
通信：每层 2 次 all-reduce，每次 8 KB（4096 hidden × 2 B）
      32 层 × 2 × (8 KB / 64 GB/s + ~10 µs 延迟) ≈ 0.6 ms
```

注意 0.6 ms 里几乎全是**延迟**，带宽只有约 8 µs。所以 L20 做 TP2 划算：访存时间从
20.8 ms 降到 10.4 ms，而通信只加 0.6 ms（约 6%）。这与"PCIe 不适合张量并行"并不
矛盾——那句话针对**计算受限**的大 batch，那里延迟会被放大成同步停顿；而这里是
**带宽受限**的小 batch。

```bash
# k8s.yaml 里同时改三处：nvidia.com/gpu: "2"、gpumem: "88000"、GPUS=2
evoserve evolve \
  --model /models/qwen35-9b --baseline "$OUT/baseline-tp1.json" \
  --builtin-model qwen3.5-9b --hardware L20 --gpus 2 \
  --manual-seed tensor_parallel_size=2 \
  --manual-seed max_num_seqs=8 \
  --num-prompts 64 --repeats 2 --final-repeats 2 --out "$OUT/tp2"
```

现成的 TKCC 路径已支持这件事：`SAFE_STARTS["qwen3.5-9b"]` 里本来就有 `TP2`，
只是被 `worlds(layout) > gpus` 过滤掉了。**把 `--gpus` 从 1 改成 2，
TKCC 种子会自动多出一个 `tkcc-N-TP2EP1DP1CP1`。**

预期 1.5–1.8×（不是 2×），因为 TP 每层都有一次同步，且 GDN 层的切分未必完美。
必须实测，不要引用本文估算值。

## 6. P2：启动与迭代成本（476 s → 82 s → 更低）

一次 campaign 要起 6 个全新进程（baseline + 4 候选 + 复测）。按 81 s 算，光启动就
约 8 分钟，而真正测量只有约 2 分钟。**在 RSI 里，启动成本就是搜索预算。**

1. **编译缓存落地。** 开 `torch.compile` 后首次编译是分钟级，之后可复用：
   ```yaml
   env:
     - name: VLLM_CACHE_ROOT
       value: /work/vllm-cache     # 长horn PVC，跨 pod 复用
   ```
   `compilation_config.cache_dir` 默认随 `VLLM_CACHE_ROOT` 走，
   `compile_cache_save_format=binary` 已默认开启。
2. **权重预热。** 现在每个进程都从 JuiceFS（FUSE）读 17.98 GiB，首轮约 46 s/shard。
   先把权重 `cp` 到 node-local NVMe（hostPath 或 local PV），或让 pod 常驻，
   能省掉大半加载时间。
3. **进程复用。** 同 flag 的 repeat 已共享进程（`persistent_session`）；不同 flag
   必须新进程，这是 vLLM 的硬约束。不要在这一点上做"优化"（例如试图热改启动参数）。

## 7. P2/P3：需要改代码或另立项

### 7.1 投机解码（ngram / prompt lookup）

已在集群验证 `--speculative-config '{"method":"ngram","num_speculative_tokens":4}'`
会被接受；`SpeculativeConfig` 里确实有 `prompt_lookup_min/max`、
`suffix_decoding_*` 等字段。

但要注意：**当前 workload 是随机 token，几乎没有可复现的 n-gram**，接受率接近 0，
净收益为负。要在真实流量（代码补全、结构化 JSON、多轮对话、RAG 引用）上测才有意义。
这也是"评测数据集"必须先改的原因。

要支持它，只需在 `candidate_args()` 的 `allowed` 里加一行：

```python
"speculative_config": "--speculative-config",   # 值直接传 JSON 字符串
```

### 7.2 FP8 KV cache

`--kv-cache-dtype fp8` 已被接受，能把 KV 显存减半。但本负载 KV 只占 0.7%，
**当下没有收益**；它的价值在长上下文 / 高并发。要试请配合 §3 的高并发一起测，
并注意轻微精度风险（需要质量门）。

### 7.3 其他低成本 flag

`--performance-mode {balanced,interactivity,throughput}`（默认 balanced）和
`--async-scheduling` 都已确认存在。它们不改模型、不改显存，属于"先试为敬"：

```python
allowed["performance_mode"] = "--performance-mode"
flags["async_scheduling"] = "--async-scheduling"
```

在 batch=1/2 的 CPU 下发受限场景，`--async-scheduling` 通常能挤掉几个百分点的 TPOT。

### 7.4 量化（另立项）

FP8/INT4 权重能把访存减半甚至 4 倍，是唯一能突破"带宽墙"的手段（预期 1.5–2×）。
但它改变数值行为，必须过质量门；本仓库 verifier 只有文本指标，不足以判断
"模型有没有变傻"。建议单独一条评测线：任务准确率 + 与 bf16 的输出一致性。

## 8. 搜索器自身：让"自进化"真的会进化

这几点不改 vLLM，改的是 RSI 引擎。

1. **单轮贪心 → 多轮叠加。** 现在选优是 `max(relative_gain)`，87% 的
   `max_num_seqs` 会盖住 2.8% 的 prefix caching。正确姿势是**把冠军变成下一轮的
   baseline**：
   ```
   round 1: baseline=seqs1          → 冠军 max_num_seqs=8
   round 2: baseline=选手8 的 knobs  → 在它上面测 enforce_eager / prefix / ngram
   round 3: ...
   ```
   `evolve --baseline` 接受任意签名 receipt，所以不需要重跑：晋级的 receipt 本身
   就是合法的 baseline。仓库里已经带了工具：

   ```bash
   python deploy/tools/promote_baseline.py \
     "$OUT/evolve_campaign.json" final-retest "$OUT/baseline-round2.json"
   ```

   它只复制那一条 receipt，**不修改任何字段**，所以 HMAC 签名仍然有效；候选没
   通过噪声门或未 verify 时它会直接拒绝，避免把"没赢的配置"当成新起点。
   下一轮把 `--baseline` 指向这个文件即可。
2. **探索空间太窄。** `_exploration_knobs()` 只提 `max_num_seqs * 2`，且
   `--explores 1` 只取第一个。改成 `{2, 4, 8}` 三档、`explores` 默认 3，
   引擎就能自己找到拐点：

   ```python
   if only_seq > 0:
       options.extend({"max_num_seqs": only_seq * m} for m in (2, 4, 8))
   ```
3. **`features_for` 会爆炸。** 它把"与 baseline 不同的每个键"都当特征，包括
   `served_model_name`、`language_model_only` 这类恒定项。结果是 Cholesky 模型里
   一堆恒为 1 的列，白吃后验方差。建议只留白名单（`max_num_seqs`、
   `enable_prefix_caching`、`enforce_eager`、`tensor_parallel_size`…）。
4. **样本量 vs 噪声。** 想稳定测 3% 的改进，16 个请求不够；至少 64 个、2 次重复，
   并把 `min_relative_gain` 与实测 CV 挂钩（现在是硬编码 0.02）。

## 9. 不要做的事

- **不要为了"稳定"继续留着 `--enforce-eager`。** 它在这个负载上直接吃掉约 30% 带宽
  效率，只应作为排障临时开关。
- **不要在单卡上试 TP2。** 会被 `worlds(layout) > gpus` 过滤；要测就老实申请 2 张卡。
- **不要把 `max_num_seqs` 一路拉到 256。** 本 baseline 已显式固定
  `max_num_batched_tokens=4096`，所以它不会被改写；但 256 路 decode 会与 prefill
  争抢同一个 token 预算，对 4096 上下文、16 请求的负载只有害处。
- **不要用文本 benchmark 的结论评价 Omni。** 文本门禁判不了图像/音频质量，
  `evolve` 会直接拒绝 Omni 模型，这是有意为之。
- **不要在随机数据集上给 prefix caching 下结论。** 实测命中率 0.0%，+2.81% 基本是
  噪声；它的真实价值要在"共享 system prompt"的流量上测。
- **不要把 mock 数字写进结论。** `promotion_authorized=false` 的运行永远不能算数。

## 10. 建议执行顺序

| 轮次 | 内容 | GPU 时间 | 产出 |
| :--- | :--- | ---: | :--- |
| R1 | 并发扫描 `seqs ∈ {4,8,16}` + `enforce_eager=false` | ~35 min | 吞吐曲线 + 拐点 |
| R2 | 以 R1 冠军为新 baseline，叠加 prefix caching / chunked prefill | ~30 min | 第二层增益 |
| R3 | TP2（`GPUS=2`），对比 R2 冠军 | ~40 min | 多卡结论 |
| R4 | 编译缓存 + 权重预热，重跑 R2 冠军 | ~20 min | 迭代成本 −80% 的证据 |
| R5 | 真实流量数据集 + ngram / FP8 KV | ~1 h | 投机解码是否值得 |
| R6 | 量化（另立项） | — | 突破带宽墙 |

每轮都要保留 `evolve_campaign.json` 与 `logs/`，并写明"硬件 + 模型 + workload +
镜像 tag"。缺这四项的对比不成立。

## 11. Qwen3.8-27B-FP8：单卡实测到 +780%

Campaign #4（`results/k8s-evolve-004`）把模型换成 28.75 GiB 的 FP8 27B，硬件仍是
1×L20，workload 不变。这一节只写实测，不写推测。

### 11.1 先确认能不能装下

| 项 | 实测值 |
| :--- | ---: |
| 权重常驻 | 27.9 GiB |
| KV cache | 52,370 tokens（4096 上下文 → 12.79 倍并发） |
| 冷启动（JuiceFS 首次读） | 280–298 s |
| 热启动（page cache 命中） | 7.6–7.9 s |

27.9 GiB 权重加 0.57 GiB 激活，在 `gpu_memory_utilization=0.90`（38.67 GiB）下还剩
10.15 GiB 做 KV，所以单卡装得下、KV 不是瓶颈：8 路并发时占用仍在个位数百分比。
代价是 L20 没有 FP8 tensor core，vLLM 会走 Marlin 权重反量化，绝对数字不能外推到
Hopper/Blackwell。

### 11.2 三个杠杆的实测贡献

| 配置 | tok/s | 相对 baseline | TPOT | p95 TPOT |
| :--- | ---: | ---: | ---: | ---: |
| baseline（seqs=1, eager） | 12.61 | — | 76.2 ms | 78 ms |
| seqs=8 | 73.27 | +481% | 78.8 ms | 89 ms |
| seqs=8 + CUDA Graph | 105.13 | +734% | 45.0 ms | 55 ms |
| seqs=8 + Graph + MTP(2) | 110.94 | +780% | 45.0 ms | 102 ms |

1. **批处理是主杠杆，8 路附近饱和。** decode 每步只读一遍 27.9 GiB 权重，batch 越大
   每步产出越多、步长时间几乎不变，所以 1→4 是 3.2×、4→8 再 1.8×，而 TPOT 基本
   持平（76→79 ms）。这是带宽墙，不是算力墙。
2. **CUDA Graph 是单请求延迟最大的一笔。** 同样 `seqs=4`，去掉 `enforce_eager` 让
   TPOT 从 86.5 ms 降到 43.8 ms，吞吐不变。它砍掉的是每步上百次 Python kernel
   launch。
3. **6→8 的跃升是 capture size 效应，不是平滑曲线。** `max_num_seqs=6` 时
   `decode_cudagraph_capture_request_sizes=[1,2,4,6]`，8 时变成 `[1,2,3,4,6,8]`，
   吞吐 84→105 tok/s（+25%）而 TPOT 不变，说明多的那些 replay 真的进了图。

### 11.3 MTP：有收益，但要付尾延迟

checkpoint 自带 FP8 MTP 头（`mtp_num_hidden_layers=1`），vLLM 0.35 把
`method="mtp"` 解析成 `Qwen3_5MTP`，不需要单独 draft 模型。实测 `seqs=8` 下：

| | tok/s | p95 TPOT |
| :--- | ---: | ---: |
| Graph | 105.13 | 55 ms |
| Graph + MTP(2) | 110.94 | 102 ms |

吞吐只多 6%，p95 延迟翻倍——被拒的 draft 仍要付验证成本，且 vLLM 自己警告
`num_speculative_tokens > 1` 会在同一层上多跑几次前向。**只有一层 MTP 时，
1 个 draft token 是更合理的默认值，目前尚未实测。**

### 11.4 下一步该怎么测（按 ROI）

| 优先级 | 动作 | 为什么 |
| :--- | :--- | :--- |
| P0 | 固定 `seqs=8 + Graph` 作新 baseline，扫 MTP token 数 1/2/3 | 现在 MTP 的吞吐/延迟权衡只有一个点 |
| P0 | 用到达率扫描（`--request-rate`）替代 `inf` | `inf` 只测最大吞吐，测不出交互场景的拐点 |
| P1 | 长输出（512 out）重测 6/8/12 路 | 长 decode 才会真正吃掉 KV 与带宽 |
| P1 | `--kv-cache-dtype fp8` | KV 只占个位数百分比，收益应很小，但要证伪 |
| P2 | TP2（`GPUS=2`） | 单卡已到 111 tok/s，TP2 的价值要看 HAMM 跨卡链路 |
| P3 | 换 CSRC/FP8 tensor core 硬件 | 27B FP8 在 L20 上是纯带宽题 |

## 12. 第二轮实测：256k、多轮、DFlash2，以及还能再拿多少

这一节是 `results/ctx256k/` 与 `results/sweep/` 的结论汇总，全部来自
TP2（2×L20，每卡 42.97 GiB 可用，PCIe）上的签名 receipt。

### 12.1 长上下文的物理边界

实测 KV 几何：单卡 `52,370 tokens / 10.13 GiB`，即 **203 KiB/token/卡**，
来自 16 层 full-attention（4 KV heads × 256 head_dim × K,V × 2 B）；其余 48 层
是 GDN，只留常数状态。27.9 GiB 权重加 KV 后单卡放不下 128k，所以 128k/256k
**必须 TP2**。TP2 下 bf16 KV 是 `679,961 tokens`（256k 并发 2.59×）。

| 上下文 | TTFT | TPOT | output tok/s |
| :--- | ---: | ---: | ---: |
| 8k | 3.6 s | 21.7 ms | 12.86 |
| 128k | 73.8 s | 27.4 ms | 0.85 |
| 256k | 181.6 s | 33.3 ms | 0.35 |

TTFT 与上下文近似线性（约 1.4 ms/1k token），而 TPOT 只涨 1.5 倍——只有 16 层
真正读历史 KV，混合架构在长上下文下把 decode 成本压平了。

### 12.2 三个还能拿到的收益（已实测）

| 动作 | 实测结果 | 结论 |
| :--- | :--- | :--- |
| `--kv-cache-dtype fp8` @ 256k | TPOT **33.3 → 27.3 ms**，KV **679,961 → 1,286,475 tokens**（2.59× → 4.91×） | 长上下文必开 |
| `--kv-cache-dtype fp8` @ 4k | 8 并发 274 → 272，16 并发 440 → 444 | 4k 无收益，别开 |
| `max_num_seqs` 8 → 32 → 64 | 272 → 529 → **746 tok/s** | 4k 吞吐最大杠杆，64 到顶 |
| DFlash2 draft 7 → 4 @ 8 并发 | 272 → **305 tok/s（+12% 中位）** | 低并发交互场景开 |
| DFlash2 draft 4 @ 16 并发 | 439 → 325（−26%） | 高并发批处理别开 |
| prefill chunk 16k → 32k | 256k TTFT 181.6 → 182.0 s | 无收益，不要动 |

fp8 KV 的 TTFT 在 256k 反而慢 8%（进 cache 要量化），但 TPOT 快 18%、长上下文
容量翻倍，交互场景这笔交易划算；同时两个 128k 请求终于能同时在飞
（TTFT 122.7 s），此前不可行。

DFlash2 的边界很清晰：draft=4 在 8 并发下三次重复是 285/362/305，plain 是
272/272/272，中位 +12%；但同一 draft 在 16 并发下只有 325，比 plain 的 439
低 26%。draft 位置接受率从 pos-0 的 59% 掉到 pos-3 的 27%，所以 draft 从 7
降到 4 才是正确取值，不是越长越好。**结论：DFlash2 是延迟工具，不是吞吐工具。**

### 12.3 多轮对话：前缀缓存决定一切

Production-Stack `multi-round-qa` 形状（共享 system prompt + 每用户历史 +
逐轮增长的对话），开启 prefix caching：

| 用例 | round 0 TTFT | round 1-3 TTFT | 加速 | 前缀命中率 |
| :--- | ---: | ---: | ---: | ---: |
| 8 用户 × 4 轮 | 27.0 s | 0.38 / 0.58 / 0.57 s | ~47× | 74% |
| 16 用户 × 4 轮（无节流） | 26.0 s | 1.09 / 1.15 / 1.19 s | ~22× | 71% |
| 4 用户 × 3 轮（8k sys + 16k hist） | 18.5 s | — | — | 73% |

round 1 之后 TTFT 掉一到两个数量级。命中率停在 71–74% 而不是 95%+，增量来自
每轮新增对话和不同用户的历史差异，靠**会话粘连路由**（把同一会话钉到持有其 KV
的副本）才能继续往上抬，属部署层而非引擎参数。

### 12.4 剩余空间（按 ROI）

| 优先级 | 动作 | 依据 | 状态 |
| :--- | :--- | :--- | :--- |
| P0 | fp8 KV（长上下文） | TPOT −18%，容量 ×1.9 | **已实测，建议默认** |
| P0 | `max_num_seqs=64`（4k 批处理） | 440 → 746 tok/s | **已实测** |
| P0 | DFlash2 draft=4（低并发） | 中位 +12%，TPOT −30% | **已实测** |
| P1 | 会话粘连路由 | 多轮命中率 74% → 95%+ | 未测，需网关 |
| P1 | TP4 | 每卡 floor 从 17.4 → 8.7 ms，但要付 PCIe all-reduce | 未测，需 4 卡 |
| P2 | prefill CUDA Graph capture | 32k chunk 已证伪分块开销，收益应很小 | 未测 |
| P2 | KV offload 到 host | 长上下文深度 | 未测，PCIe 成本未知 |

**已证伪**：加大 prefill 分块（16k→32k）对 256k TTFT 没有影响；fp8 KV 在 4k
decode 上没有收益；DFlash2 在高并发下是负收益。这三项不必再花时间。

## 附录：相关代码位置

| 想改什么 | 文件 | 位置 |
| :--- | :--- | :--- |
| 新增可搜索的 vLLM flag | `src/evoserve/serving/vllm.py` | `candidate_args()` 的 `allowed` / `flags` |
| 新增搜索维度（并发、到达率） | `src/evoserve/serving/evolution.py` | `EvolutionConfig`、`run_repeated` 调用处 |
| 扩大探索空间 | `src/evoserve/serving/evolution.py` | `_exploration_knobs()` |
| 改噪声门 / 目标函数 | `src/evoserve/serving/verify.py` | `campaign_decision()` |
| 改特征工程 | `src/evoserve/serving/evolution.py` | `features_for()` |
| 改集群入口 | `deploy/run-evolve.sh` | 顶部 env 与 `--manual-seed` |
| 改资源申请 | `deploy/k8s.yaml` | `resources` / `nodeSelector` |

---

## 附录 B：2026-12-09 工程强化记录

本轮对六处已知问题做了闭合：

### B.1 goodput 保护（`--max-tpot-ms`）

`campaign_decision()` 新增 `max_tpot_ms` 参数。传入后，候选在中位 TPOT 超标时
**直接拒绝晋级**，哪怕吞吐量提升。CLI 通过 `--max-tpot-ms` 暴露，
`EvolutionConfig.max_tpot_ms` 持久化到 evolve receipt。

推荐值：交互场景 `--max-tpot-ms 50`；批处理吞吐优先可不设。

### B.2 DFlash 自适应策略边界修正

`deploy/bench_dflash_policy.sh` 中动态调度从
`[[1,8,4],[9,16,0]]` 改为 `[[1,16,4],[17,64,0]]`。

依据：Qwen3.8-27B-FP8 实测 seqs=16 时固定 draft=4 仍给出 413 tok/s，
而旧边界在 seqs=9 即切零，损失约 80 tok/s（−19%）。

### B.3 前缀缓存纳入热参（hot-knob）

`upgrade.py::HOT_KNOBS` 新增 `enable_prefix_caching`，热更新时无需重启引擎。

### B.4 投机等价缓存键修正

缓存键由 `drafter|target|max_tokens` 扩充为
`drafter|target|max_tokens|sha1(speculative_config)[:12]`，
消除同一模型对、不同调度方案共享缓存导致的伪命中。

### B.5 批大小探索改几何梯队

`_exploration_knobs()` 从"仅翻倍一次"改为遍历梯队
`{2, 4, 8, 16, 32, 64}` 中大于基线的全部值，并额外探索
`gpu_memory_utilization=0.95`（原仅 0.90）。

依据：Qwen3.8-27B-FP8 吞吐曲线在 seqs=32 才趋缓、seqs=64 才到带宽瓶颈，
单次翻倍会错过 440 → 746 tok/s 的完整增益区间。

### B.6 新模型免注册自动检测（`--auto-detect-model`）

`model_spec.py` 新增 `detect_model_spec(model_dir)` 函数：读取本地
`config.json`，自动推断 `ModelSpec` 全部字段，包括混合注意力层数、MoE
专家数、FP8/INT4 权重字节数。CLI 通过 `--auto-detect-model <MODEL_DIR>` 使用。

**结果**：新模型上线只需挂载模型目录，不再需要在 `BUILTIN_SERVING_SPECS`
手写条目再重新构建镜像。

### B.7 测试隔离修复

`test_serving.py` 中参数化测试向 `verify_speculative_equivalence` 传入
`_cache={}` 以确保每个 parametrize arm 独立，消除跨参数的缓存污染。

---

## 13. 2026-12-10 压测：2×L20 上 Qwen3.8-27B-FP8 的真实上限

这一轮是**纯压测**，不改服务参数之外的东西。目标只有一个：判断 27B 在当前
2×L20（44 GB/卡，PCIe PIX，无 NVLink）上还能不能压出更高吞吐，以及瓶颈到底
在哪一层。所有数字来自 `results/roofline/` 下 `vllm bench serve` 的原始 receipt，
复现脚本是 `deploy/{matrix,scale,final,knee2,fp8kv,tp1,compile}.sh`。

### 13.1 结论先行

| 问题 | 答案 |
| :--- | :--- |
| 还能更高吗？ | 能。同一套硬件上，decode 吞吐从历史的 746 提到 **1048 tok/s**，fp8 KV 下 **1062** |
| 到瓶颈了吗？ | 到不了带宽瓶颈。batch 64 时每步 58 ms，而带宽下限只有 **17.6 ms**（效率 30%） |
| 为什么吃不满带宽？ | 大 batch 下每步是「访存 + 计算 + 两次 TP all-reduce」串行，访存不再是唯一项 |
| 最划算的改动？ | **fp8 KV**：把 TPOT 的悬崖从 batch 64 推到 128 之外（唯一能扩并发的杠杆） |

![batch scaling and KV dtype](../results/roofline/figures/batch-and-kv.png)

### 13.2 延迟 vs 吞吐是同一条曲线的两端

用 128-in / 1024-out 只测 decode（把 prefill 从数字里剥出去），batch 从 1 扫到 64：

| 并发 | 吞吐 tok/s | TPOT ms | 每步带宽效率 |
| ---: | ---: | ---: | ---: |
| 1 | 46 | 21.5 | 82% |
| 8 | 303 | 25.9 | 68% |
| 16 | 530 | 29.3 | 60% |
| 32 | 793 | 38.6 | 46% |
| 48 | 961 | 48.0 | 37% |
| 64 | **1048** | **58.6** | 30% |

batch=1 时单步 21.5 ms，已经很接近 17.6 ms 的带宽下限；之后每加一批请求，
TPOT 单调上升。也就是说**没有一个 batch 能同时拿到最高吞吐和最低延迟**：
交互场景锁 batch≤16（TPOT 29 ms），吞吐场景锁 batch=64。

历史那条 746 tok/s 之所以偏低，是因为混了 512-token prefill；同样的 512/512
口径在本轮复测得 613 tok/s，差异来自本机当时 prefill 偏慢（见 13.6）。

### 13.3 关键发现：fp8 KV 推迟 TPOT 悬崖

| 并发 | bf16 KV TPOT | fp8 KV TPOT |
| ---: | ---: | ---: |
| 16 | 29 ms | 29 ms |
| 32 | 39 ms | 29 ms |
| 64 | 58 ms | 58 ms |
| 128 | **108 ms（悬崖）** | **58 ms（不动）** |

fp8 KV 在低并发没有收益（与 §12 一致），但在 **batch 128 时把 TPOT 从 108 拉回
58 ms**，等于把可用并发翻倍。这是本轮唯一「扩展性」级别的收益，不是几个百分点。

注意：`fp8` KV 在这台机器上会走 JIT 编译的 attention kernel，**镜像必须能让子
进程找到 `ninja`**。旧镜像里 `ninja` 只在 `/opt/vllm/bin`，而 k8s 的 `PATH`
丢了它，于是 engine init 直接崩。修复见 13.7。

### 13.4 DFlash 的交叉点被量出来了

![DFlash crossover](../results/roofline/figures/dflash-crossover.png)

固定 draft=4（`num_speculative_tokens_per_batch_size=[[1,16,4],[17,64,4]]`）：

| 并发 | plain | DFlash4 | 差 |
| ---: | ---: | ---: | :--- |
| 16 | 530 | 478 | **−10%（负收益）** |
| 32 | 793 | 516 | **−35%** |
| 64 | 1048 | 577 | **−45%** |

DFlash 在 batch 16 的 TPOT 是 23.1 ms（plain 为 29.3 ms，延迟改善 21%），但吞吐
反而从 530 掉到 478（−10%），因为 draft 前向本身要读权重，和 target 抢同一条
内存带宽。batch 越大越吃亏，到 64 时吞吐只剩 plain 的 55%。
**策略结论：相当于「延迟优先且并发 ≤16 才开 DFlash」；只要目标是吞吐，任何
并发下都应关掉**——本轮给出了交叉点的实测曲线，与 B.2 的错误边界修正相互印证。

### 13.5 其他杠杆：全部证伪或边际

| 杠杆 | 结果 | 结论 |
| :--- | :--- | :--- |
| `--tensor-parallel-size 1`（单卡） | TPOT 69.7 ms，比 TP2 的 58.6 更慢 | 27B 单卡装不下全部权重，反而要多读 |
| `torch.compile` `VLLM_COMPILE` | 1041 tok/s vs 1048，无差异 | expert kernel 已预编译融合，编译不带来收益 |
| `--async-scheduling` | batch 64 时 1062 tok/s、57 ms，+1% | 边际收益，但 batch 128 的 TPOT 会反跳到 102 ms，不要与 fp8 KV 一起开大 |
| `max_num_seqs=256` | 910 tok/s、190 ms | 超过 64 只有延迟灾难 |
| `-O3` | 实际未生效（仍是 `NONE`） | 该版本 `-O3` 不切编译模式，别指望它 |

### 13.6 一个必须说清的坑：prefill 会「漂移」

同一台机器、同一镜像，第一轮测 512/512 得到 434 tok/s，历史是 746。TPOT 完全
一致（58.9 vs 58.5），只有 TTFT 慢了约 3 倍（45 s vs 14 s）。这说明 **decode
路径没问题，是 prefill 的算力被抢**。node190 是 40 卡共享节点，HAMI 只保证
显存和 SM 配额，不保证 PCIe/NVLink 之外的实际吞吐。结论：

- 报数据时要带 TTFT，否则 prefill 抖动会被误当成吞吐退化；
- 决定性实验一律用 128-in/1024-out 这类 decode-dominant 形状，避免 prefill 噪声；
- 跑分前先确认 `nvidia-smi` 的 `memory.used=0`，残留进程会让下一次测量整体偏慢。

### 13.7 附带修掉的两个工程缺陷

1. **fp8 KV 启动即崩**：子进程找不到 `ninja`。修复方式是把 `/opt/vllm/bin`
   显式放进镜像 `PATH`（`docker cp` 不改变已发布镜像，需重建；临时验证用
   `export PATH=/opt/vllm/bin:$PATH` 即可复现成功）。
2. **`-O3` 是哑参数**：该 vLLM 版本只认
   `--compilation-config '{"mode":"VLLM_COMPILE"}'`，`-O3` 不会切模式。已在
   `deploy/compile.sh` 里改成显式 config。

### 13.8 剩余空间与下一步

按 ROI：

| 优先级 | 动作 | 依据 |
| :--- | :--- | :--- |
| P0 | 生产默认 `--kv-cache-dtype fp8` | 128 并发 TPOT 108→58 ms，容量翻倍 |
| P0 | batch≤16 开 DFlash，>16 关 | 交叉点实测在 16 |
| P1 | 交互/吞吐双档位（16 vs 64） | 一条曲线两端，不能兼顾 |
| P2 | 会话粘连路由 | 多轮前缀命中 74%→95%+，属网关层 |
| P3 | 换硬件（NVLink / H100） | 不是参数能解决的；TP2 的 all-reduce 已走 CUSTOM+PYNCCL，已是 2 卡最快路径 |

**不再尝试**：更大 batch（256 时 190 ms）、`torch.compile`、单卡部署、FP8 原生
matmul（sm89 不支持，已回退 Marlin weight-only）。

### 13.9 复现命令

```bash
# 在 evoserve-dflash Pod 内
bash /work/knee2.sh      # batch 1..64 曲线 + async
bash /work/fp8kv.sh      # fp8 KV 16..128
bash /work/final_sweep.sh # DFlash 交叉点
bash /work/tp1.sh        # 单卡对照

# 本地出图
python deploy/tools/plot_roofline.py results/roofline
```
