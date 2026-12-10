# EvoServe 架构总览

> 本文档面向新贡献者和项目使用者，完整描述 EvoServe 的设计目标、模块边界、数据流和关键决策。

---

## 1. 设计目标

EvoServe 是一个**自演化推理引擎**，核心思路是把"调参"变成一个可测量、可验证、可持久化的闭环——而不是人工凭经验试探。它组合了三篇论文的不同层次：

| 来源 | 解决什么问题 |
| :--- | :--- |
| **InfraRSI** (arXiv:2611.11558) | 如何在噪声环境下做统计高效的超参搜索，并把历史经验迁移到新硬件 |
| **TKCC** (arXiv:2611.14681) | 如何用成本模型快速筛选合法并行布局，不用每个布局都实际跑一遍 |
| **InferRSI / RSInfer / SpecPilot** | 如何在推理服务场景下实现热更新（不停机），以及如何验证加速路径的等价性 |

三者合力构成一条完整的 **RISE 循环**：Propose → Measure → Verify → Learn → Retest（Retest 完成后结果进入经验库，下次搜索直接获得先验）。

---

## 2. 完整架构图

```mermaid
flowchart TD
    %% ─── 入口 ───────────────────────────────────────────────────────
    subgraph CLI["CLI 入口 (cli.py)"]
        cmd_evolve["evoserve evolve"]
        cmd_search["evoserve search"]
        cmd_bench["evoserve bench"]
    end

    %% ─── 外部 Agent ─────────────────────────────────────────────────
    subgraph AGENT["外部 Agent 边界 (proposals.py)"]
        ext_agent["外部 LLM / 规则 Agent"]
        proposal["AgentProposal\n(proposal_id, knobs, hypothesis)"]
        prop_valid["形状验证\n标量/结构化旋钮白名单"]
        ext_agent -->|"JSON / 文件 / 子进程"| proposal
        proposal --> prop_valid
    end

    %% ─── TKCC 布局层 ─────────────────────────────────────────────────
    subgraph TKCC_LAYER["TKCC 布局成本模型 (tkcc/cost_model.py + serving/model_spec.py)"]
        model_spec["ModelSpec\n自动读取 config.json"]
        tkcc_rank["TPM 排序\n枚举合法并行布局"]
        tkcc_seeds["CandidateSeed 列表\n(origin=tkcc)"]
        model_spec --> tkcc_rank --> tkcc_seeds
    end

    %% ─── 核心演化控制器 ──────────────────────────────────────────────
    subgraph CAMPAIGN["演化控制器 (serving/evolution.py)"]
        evo_cfg["EvolutionConfig\n模型/硬件/预算/重复次数"]
        candidate_queue["候选队列\n优先级: agent > tkcc > exploration"]
        rise_loop["RISE 主循环\n(budget_trials 轮)"]
        evo_cfg --> candidate_queue
        tkcc_seeds --> candidate_queue
        prop_valid -->|"合法 knobs"| candidate_queue
        candidate_queue --> rise_loop
    end

    %% ─── InfraRSI 统计层 ─────────────────────────────────────────────
    subgraph INFRARSI["InfraRSI 统计模型 (infrarsi/)"]
        cholesky["Cholesky 时间模型\n(models.py)\n在线贝叶斯后验更新"]
        tobit["Tobit 内存台账\n(models.py)\n右截尾 OOM 观测"]
        exp_bank["ExperienceBank\n(experience.py)\n跨硬件 Observation + Effect"]
        comp_search["CompositionalSearch\n(search.py)\n多起点 / 大旋钮探测 / 信任域逃逸\n禁忌集 / bundle 补全 / 冲突修复"]
        exp_bank -->|"距离加权先验 priors()"| cholesky
        cholesky -->|"后验均值+不确定性打分"| comp_search
        tobit -->|"可行性概率"| comp_search
    end

    %% ─── vLLM 服务后端 ───────────────────────────────────────────────
    subgraph BACKEND["vLLM 服务后端 (serving/vllm.py)"]
        vllm_srv["vllm serve 进程\n(每候选独立进程)"]
        bench_run["vllm bench serve\n(num_prompts × input/output_len)"]
        dflash["DFlash2 加速路径\n--speculative-model"]
        receipt_raw["原始计量 Receipt\n(tok/s, TTFT, TPOT, 完成率)"]
        vllm_srv --> bench_run
        bench_run --> dflash
        bench_run --> receipt_raw
    end

    %% ─── 合约与签名 ──────────────────────────────────────────────────
    subgraph CONTRACT["合约层 (contracts.py)"]
        task_contract["TaskContract\n任务 ID / 负载 / 精度菜单 / 内存上限\n噪声基底 / 冻结文件摘要"]
        signer["ReceiptSigner\nHMAC-SHA256 签名"]
        signed_receipt["已签名 Receipt\n(tamper-evident)"]
        receipt_raw -->|"canonical_json"| signer
        signer --> signed_receipt
    end

    %% ─── 验证层 ──────────────────────────────────────────────────────
    subgraph VERIFIER["5 层验证器 (serving/verify.py)"]
        v1["L1 执行层\n服务器存活 / 请求完成率"]
        v2["L2 负载层\nprompt 数 / token 长度一致"]
        v3["L3 配置层\n实际启动参数 == 请求参数"]
        v4["L4 质量层\nDFlash 等价性验证"]
        v5["L5 时序层\n噪声门控: Δ > noise_floor × √2"]
        signed_receipt --> v1 --> v2 --> v3 --> v4 --> v5
        v5 -->|"accepted=True/False + reason"| serving_verdict["ServingVerification"]
    end

    %% ─── 学习与回放 ──────────────────────────────────────────────────
    subgraph LEARN["在线学习 (infrarsi/)"]
        learn_ok["接受: log(ref/step_s) → Cholesky 更新"]
        learn_oom["OOM: 右截尾下界 → Tobit 更新"]
        learn_conflict["冲突: tuple 加入禁忌集"]
        learn_patch["数值/时序失败: patch 组合入禁忌"]
        store_obs["Observation 存入 ExperienceBank"]
        serving_verdict --> learn_ok & learn_oom & learn_conflict & learn_patch
        learn_ok --> store_obs --> exp_bank
    end

    %% ─── 晋升与热更新 ────────────────────────────────────────────────
    subgraph UPGRADE["热更新梯队 (serving/upgrade.py)"]
        rung_decide["变更分类\n新旧 knobs 对比"]
        rung_hot["Rung 1: HOT_KNOB\n调度器变量原地重绑\n(max_num_seqs 等)"]
        rung_weight["Rung 2: WEIGHT_SWAP\n权重原地 reload\n需要 drain 在途请求"]
        rung_bg["Rung 3: BLUE_GREEN\n新副本上线 → 旧副本下线\n需要新进程"]
        rung_restart["Rung 4: RESTART_ONLY\n几何变更: TP/PP/量化/dtype\n需要完整重启"]
        final_retest["独立新进程终测\n(final_repeats 轮)"]
        rung_decide --> rung_hot & rung_weight & rung_bg & rung_restart
        rung_hot & rung_weight & rung_bg & rung_restart --> final_retest
    end

    %% ─── 结果输出 ────────────────────────────────────────────────────
    subgraph OUTPUT["结果与持久化"]
        results_json["results/evolve/\ncampaign_*.json"]
        perf_charts["docs/PERFORMANCE.md\n性能图表"]
        exp_persist["experience_bank.json\n跨活动持久化"]
    end

    %% ─── 主数据流连接 ────────────────────────────────────────────────
    cmd_evolve --> evo_cfg
    cmd_search --> comp_search
    rise_loop -->|"下一候选 (Cholesky 打分)"| comp_search
    comp_search -->|"CandidateSeed (origin=exploration)"| candidate_queue
    rise_loop -->|"构造 vllm 参数"| vllm_srv
    task_contract -->|"内存上限 / 噪声基底"| rise_loop
    serving_verdict -->|"accepted?"| rung_decide
    final_retest -->|"confirmed speedup"| results_json
    final_retest -->|"verified Observation"| store_obs
    exp_bank -->|"save()"| exp_persist
    results_json --> perf_charts
```

---

## 3. 模块职责速查

| 模块 | 文件 | 核心职责 |
| :--- | :--- | :--- |
| `cli.py` | 入口 | 命令行解析，组装 `EvolutionConfig` / `SearchConfig` |
| `contracts.py` | 合约层 | `TaskContract`（信任边界）、`ReceiptSigner`（HMAC-SHA256 防篡改） |
| `serving/proposals.py` | Agent 边界 | `AgentProposal` 接收外部 LLM 建议，白名单校验旋钮 |
| `serving/model_spec.py` | 模型自动检测 | 读取 `config.json` 推断参数量/架构，驱动 TKCC 布局枚举 |
| `tkcc/cost_model.py` | 布局成本模型 | 枚举合法 TP/PP/EP 组合，按 TPM 排序，生成初始候选种子 |
| `serving/evolution.py` | 演化控制器 | RISE 主循环：候选队列、度量调度、晋升决策 |
| `serving/vllm.py` | vLLM 后端 | 启动 `vllm serve`、调用 `vllm bench serve`、DFlash2 验证 |
| `serving/verify.py` | 5 层验证器 | 执行→负载→配置→质量→时序，逐层短路，返回 `ServingVerification` |
| `serving/upgrade.py` | 热更新梯队 | 变更分类为 `Rung` 枚举，确定最小代价的上线策略 |
| `infrarsi/search.py` | 组合搜索 | Cholesky 打分、多起点初始化、大旋钮探测、信任域逃逸 |
| `infrarsi/models.py` | 统计模型 | Cholesky 时间代理（在线更新）、Tobit 内存台账（右截尾） |
| `infrarsi/experience.py` | 经验库 | `ExperienceBank`：存储 `Observation`/`Effect`，跨硬件距离加权先验迁移 |
| `infrarsi/sim.py` | 训练模拟器 | 训练场景下的候选执行与计量（CPU-only 复现用） |
| `verifier.py` | 训练验证器 | 16 条训练不变式（数值漂移、步长、梯度范数等） |
| `experiments.py` | 实验运行器 | 批量活动编排，聚合多工作负载结果 |
| `ablations.py` | 消融实验 | 逐组件开关对比，量化各机制贡献 |

---

## 4. 核心数据流：一次完整的演化活动

```
① CLI 解析参数，读取 experience_bank.json（如存在）
       ↓
② ModelSpec 自动检测模型架构，TKCC 枚举合法布局 → 生成初始候选种子
       ↓
③ 外部 Agent（可选）注入 AgentProposal → 白名单校验 → 插入候选队列（最高优先级）
       ↓
④ ExperienceBank 向 Cholesky 时间模型注入距离加权先验
       ↓
⑤ RISE 主循环（每轮）：
   a. CompositionalSearch 按 Cholesky 后验均值 + 不确定性 + 内存可行性打分，选下一候选
   b. 构造 vLLM 启动参数（candidate_args），新建 vllm serve 进程
   c. vllm bench serve 度量；DFlash2 路径额外做等价性验证
   d. ReceiptSigner 对原始计量结果 HMAC 签名，生成不可篡改 Receipt
   e. ServingVerifier 5 层检查：失败立即短路，记录原因
   f. 在线学习：
      - 接受 → Cholesky 更新，Observation 存入 ExperienceBank
      - OOM → Tobit 右截尾更新
      - 冲突/数值失败 → 加入禁忌集
       ↓
⑥ 预算耗尽 or 早停 → 晋升阶段
   - upgrade.py 判断变更类型 → 选最小代价 Rung
   - 独立新进程终测（final_repeats 轮），确认增益 > noise_floor
       ↓
⑦ 结果序列化到 results/evolve/campaign_*.json
   ExperienceBank 持久化到 experience_bank.json（供下次活动热启动）
```

---

## 5. 热更新梯队详解

RSInfer 和 SpecPilot 的核心贡献之一是把"停机换配置"降级为尽可能轻量的操作：

```
变更范围                          Rung          是否需要新进程    是否需要 drain
────────────────────────────────────────────────────────────────────────────
max_num_seqs / max_num_batched_tokens
enable_prefix_caching             HOT_KNOB (1)      否               否
────────────────────────────────────────────────────────────────────────────
权重文件路径变更（同架构）          WEIGHT_SWAP (2)   否               是
────────────────────────────────────────────────────────────────────────────
其他服务参数（sampling 等）         BLUE_GREEN (3)    是（新副本先起）  否
────────────────────────────────────────────────────────────────────────────
TP/PP/量化/dtype/max_model_len     RESTART_ONLY (4)  是              是
```

决策函数 `classify_change()` 对新旧 knobs 做集合差，按上表优先级取最高 Rung，确保"最小化停机代价"的原则被工程化地执行，而非依赖人工判断。

---

## 6. DFlash2 加速路径的等价性验证

SpecPilot 的核心思想在 `serving/vllm.py` 中体现：加速配置（DFlash2 投机解码）**只有在输出等价于 baseline 时才被接受**。等价性验证在 ServingVerifier 的 L4（质量层）执行：

- 对相同 prompt 集分别跑 baseline 和 DFlash2 路径
- 对比 token 序列（或 logprob 分布），超出容忍阈值则判不等价
- 不等价的候选在 L4 短路，不进入 L5 时序比较，也不更新经验库

这确保了"速度提升"和"输出正确"两个目标不能互相牺牲。

---

## 7. 经验迁移机制

`ExperienceBank` 实现了 InfraRSI 第 5 节的跨硬件迁移：

- 每条 `Effect` 记录包含：机制名（如 `fp8=on`）、`log_speedup`、`Environment`（GPU SKU / 节点数 / 并行布局）
- `priors()` 方法按 `Environment.distance()` 计算加权均值，同 SKU 同 family 的记录默认排除（`exclude_same_task=True`），避免过拟合同一工作负载
- 结果作为 Cholesky 时间模型的初始先验均值注入，让搜索第一步就有方向感
- `seed_bank_from_table()` 内置 11 组论文实测种子包（H20/H100/H200，不同参数量），冷启动无需历史数据

---

## 8. 架构评估

**优点**

- **端到端可验证**：每次度量结果都经过 HMAC 签名，5 层验证器逐层把关，不存在"数据美化"的入口。
- **统计效率高**：Cholesky 在线贝叶斯代理在 10–20 次试验内通常已收敛，远优于网格搜索；Tobit 右截尾处理 OOM 而不是简单丢弃信息。
- **热更新梯队工程化**：4 级 Rung 决策函数把变更类型和上线策略解耦，扩展新旋钮只需修改 `HOT_KNOBS` / `GEOMETRY_KNOBS` 集合。
- **跨模型可移植**：`--auto-detect-model` + `ModelSpec` 消除了每个新模型都要手写注册的爬坡成本；新模型来了，TKCC 成本模型自动生成初始候选。
- **经验可积累**：`ExperienceBank` 持久化后，下次活动从已知好配置出发，不重复探索。

**当前局限与改进方向**

- **vLLM 进程隔离 vs. 真正热重载**：现阶段 WEIGHT_SWAP 和 BLUE_GREEN 仍需新进程或 drain，真正的无停机原地参数替换受限于 vLLM 内部的 CUDA graph 捕获机制，需要 vLLM 上游支持（见 `LIVE_UPGRADE.md`）。
- **搜索空间固定**：`KNOB_SPACE` 目前硬编码在 `search.py`，新版 vLLM 引入的旋钮需要手动添加；可考虑从 vLLM 的 `EngineArgs` schema 自动派生。
- **多节点 DP/EP 覆盖有限**：TKCC 成本模型对多节点 MoE（EP > 1）的 TPM 估算依赖手工校准的 roofline 参数，在新 GPU SKU 上可能不准。
- **等价性验证覆盖**：L4 的 DFlash2 等价性检查基于 prompt 集采样，对长上下文多轮对话场景的覆盖需要进一步扩展（见 `RSINFER_SPECPILOT.md`）。

---

## 9. 相关文档索引

| 文档 | 内容 |
| :--- | :--- |
| `docs/EVOLUTION.md` | RISE 循环参数详解与调参建议 |
| `docs/LIVE_UPGRADE.md` | 热更新梯队实现细节与限制 |
| `docs/METHOD_MAPPING.md` | 论文章节 → 代码位置对照表 |
| `docs/PAPER_NOTES.md` | 论文精读笔记与复现说明 |
| `docs/PERFORMANCE.md` | GPU 实测数据与图表 |
| `docs/RELATED_WORK.md` | 与 RSInfer / SpecPilot 的关系 |
| `docs/RSINFER_SPECPILOT.md` | SpecPilot 投机解码与 RSInfer 分层逻辑的集成说明 |
| `docs/VLLM_BACKEND.md` | vLLM 参数映射与已知兼容性问题 |
