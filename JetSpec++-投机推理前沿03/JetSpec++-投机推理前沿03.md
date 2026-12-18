# 投机推理前沿 03｜JetSpec++：把草稿藏进验证窗口

> **在目标模型验证的几毫秒空档里，把下一块的草稿猜好、修好**

并行草稿模型把「写一块」压到一次前向，却仍排在目标模型的验证后面：它要读目标的隐状态，而隐状态只在验证结束后才有，于是每一轮仍是先验证、再起草，这几毫秒原样压在关键路径上。JetSpec++ 把两段并成流水线：一张 GPU 验证块 t 的同时，另一张 GPU 先用一个预测 adapter 补出目标在块 t 各位置的隐状态，再用复用目标上层的 decoder 给「接受几个 token、bonus 是什么」的每种结果打分，取分数最高的若干结果批量起草块 t+1 并修正；验证结束，真实结果直接命中缓存（8B 约 92% 的轮），未命中才退回一次常规起草。借来的等待时间顺手做块内自修正：刷新隐状态、换掉第一个与 decoder 分歧的 token、再用 Jacobi 迭代重写后面。每个提交的 token 仍走标准拒绝采样，输出分布不变。GB200 双卡上，Qwen3-8B 的 MATH-500 单请求 1,361 tok/s（对自回归 7.45×、对 DSpark 1.51×），七基准平均每轮接受长度 8.94（DSpark 6.89），验证之外的草稿耗时从 3.80 ms 压到 0.66 ms。

---

## 1. 解决什么痛点

### 1.1 一条被算漏的账：草稿在关键路径上

投机解码每轮耗时 `L = (T_draft + T_verify) / τ`。这两年都在卷 τ，加号左边的 `T_draft` 少有人动。麻烦在于，从 EAGLE 起的主流草稿器（DFlash、DSpark、Domino、DSpine、JetSpec）都要读目标模型的隐状态，而新位置的隐状态只有验证跑完才有。于是草稿只能等：8B 目标验证 6.2 ms，DSpark 起草 3.8 ms，一轮 9.92 ms 里近四成在等草稿。草稿多花 1 ms，延迟就多 1 ms，τ 再高也换不成吞吐。

### 1.2 并行草稿的两处硬伤

DFlash 式并行草稿一次前向吐整块，却有两个毛病。一是**位置之间互相看不见**（prefix-blind）：每位的分布只是对前驱取平均后的边际，拼起来会出「of problem」「一辆猫」这种不搭的块。二是**前缀验收只认最长正确前缀**：第 4 位错，后面 11 位写得再好也一并作废，第一个错位就是整块的上限。

### 1.3 同期重叠方案为何不够

把下一轮起草叠进当前验证不是新想法，SSD 已经这么做。但 SSD 用不上目标隐状态，只能拿自回归草稿器（Qwen3-0.6B），每轮只猜 4 个 token（验证预算 5），拿不到特征带来的接受长度。另有几条路：提前读部分层拿一个粗糙的目标信号（Mirror 一类）；对多种结果各备一条分支（SpecBranch）；或像 DPara 那样把 DSpark 的骨干在每种 k 下都预计算一遍——没有回退，代价也重。卡点很清楚：验证没回来时，既不知道结果 `(k, a)`，也没有目标模型对新位置的隐状态。

### 1.4 问题收窄成一句话

能否在验证结束前就把「下一块的锚点 + 目标隐状态」猜出来，让依赖目标特征的并行草稿器也提前开跑，再把省出来的空等时间用来把草稿修得更准？

---

## 2. 原理介绍

按数据流走一遍共六步，一句话：**先猜结果、预热下一块，边等边修第一处错**。

1. **流水线**：块 t 在 GPU A 上验证，GPU B 同时起草块 t+1。验证返回真实 `(k, a)`，与推测缓存里的某一行对上即命中、直接取用；对不上就回退一次普通起草（只多这一轮）。
2. **adapter 补隐状态**：为块 t 的 16 个位置，在草稿要读的 5 个目标层各预测一份隐状态。5 个模块共 12 层，从目标的对应层初始化、单独训练，注意力读已验证前缀的真值缓存加低层预测；损失是 Smooth L1 加余弦，按位置到达概率 `ω` 的 κ=1/2 次幂加权。8B 约 2.32B 参数。
3. **decoder 给结果打分**：复用目标最上两层加末层范数和 LM head，全冻结、不训练。对预测隐状态做因果注意力，一行给出该位置的下一词分布，一次前向就得到每个结果的概率：`P(k) = p̂₁···p̂_k(1−p̂_{k+1})`，`P(k,a) = p̂₁···p̂_k·p̂(a|k)`。为压住长 k 上的误差累积，再用 6 个特征（草稿 top-1 logit、decoder 给的 logit、是否 top-1、其余词的最大重归一概率、位置、偏置）做逻辑回归校准，每轮取分数最高的 B 个结果。
4. **批量起草**：每个选中的结果 `(k, a)` 占一行——锚点 a，加上块 t 已知的前 k 个草稿 token，配预测隐状态；所有行一次前向起草完，赶在验证窗口里做完。
5. **自我修正**：草稿改吃真实 token、块内做因果注意力，每位能看到前面已写的 token（Jacobi 迭代）。两轮之间插一次「模拟验证」：context refresh 让 adapter 重预测当前草稿的隐状态，anchor replacement 让 decoder 找出第一个与自己不一致的位置、写入自己的 token 并固定该前缀，下一轮只重写其后。J1-R1 是一轮刷新加一轮迭代，J3-R3 是三轮。
6. **训练要配套**：草稿模型改用真实 token 输入（不再用 mask 占位），在「前缀干净、后缀加噪」的块上学改写——前缀长度 m=0 的概率 0.25、m=1…15 各 0.05；损失用前向 KL。

![JetSpec++ 原理总览：时间轴、前瞻起草与自我修正](images/fig1-jetspec-overview.png)

> 图 1 · ① GB200 双卡每轮时间：DSpark 的 9.92 ms 里 3.76 ms 在等草稿，JetSpec++ 把起草（前瞻预测 → 批量起草 → 修正）压进 6.23 ms 的验证窗口，露出 0.61 ms；② 前瞻起草三件套——adapter 补隐状态、decoder 打分、选最高的 B 个结果批量起草，命中直接取用、未命中回退一轮；③ 自我修正三步。数字取自论文 Table 3 / Table 5 与附录 A、E。

两点补充。一是**猜错了怎么办**：adapter、缓存、换锚点改的都只是「提出什么」，每个 token 仍由目标模型按拒绝采样验收，输出分布与目标模型一致；fp32 下 8 个 prompt 各 256 个 token 与自回归逐位相同。二是**为什么先修第一个分歧**：前缀验收下第一个错位之后全作废，把第一处改对，后面才有正确前文可依。消融里纯迭代（J0→J3）只把 τ 从 5.54 抬到 6.81，加上刷新与换锚点后到 9.78；收益大头是换锚点——只刷新不换锚点，最多只有带换锚点时增益的 34%。

![JetSpec++ 细节：adapter 与 decoder 怎么预测、块怎么被改写](images/fig2-jetspec-details.png)

> 图 2 · A 前瞻模块：adapter 逐层补目标隐状态，复用目标上层的 decoder 给出每个结果的概率，校准后取最高的 B 个；B 打分与选行：6 个特征、56 条留出 prompt、三种选行规则的命中率对照；C 训练改写与消融：token 输入 + 干净前缀、前向 KL，预测隐状态保住 95~98% 的 τ。

规模与开销：草稿模型 **1.05B** 参数（8B 目标）/ 1.73B（27B），仍是 5 层、块大小 16；adapter 2.32B / 4.47B；decoder 不新增参数。训练成本见 3.2 节。

---

## 3. 服务部署

**不走 vLLM / SGLang 插件，自带一套独立引擎（`jetspec` 包），两张卡分工：目标模型在 GPU A 验证，草稿侧在 GPU B 起草。** 论文与仓库都以 batch size 1、greedy、CUDA Graph 为基准。评测栈：GB200 双卡，8B 跑 J1-R1，27B 跑 J3-R3。

### 3.1 环境

- Linux + **两块可 peer access 的 CUDA GPU** + CUDA 编译器（ninja）；仓库支持卡型：A100 / B200 / GB200。
- 按平台装锁文件：`pip install --no-deps -r jetspec/engines/jetspec_plus_plus/requirements/requirements-x86_64.lock`（A100、B200）或 `requirements-gb200-aarch64.lock`（GB200，需加 `--extra-index-url https://download.pytorch.org/whl/cu128`）。装完再 `pip install --no-deps -e .`。**别换依赖版本**：仓库明说解析过的环境会改变输出 token。
- 权重三件套：`hf download JetSpec/jetspec-plus-plus-qwen3-8b --local-dir jspp-8b`，草稿在根目录、adapter 在 `adapter/`、校准在 `calibration/`；drafter 1.05B、bf16，引擎从目标模型取嵌入和 LM head。
- 首次运行编译内核，几分钟（缓存 `~/.cache/jetspec-plus-plus`，可用 `--cache-root` 改）。

### 3.2 训练与权重

论文把数据、超参、loss 权重写全了，但**训练脚本没开源**（仓库只有推理侧与评测脚本）。复现一套新模型是一笔实打实的开销：草稿模型用 800k 序列（目标模型 greedy 生成）训 6 个 epoch，lr 3e-4、batch 16、序列 3072（8B）/ 4096（27B），**347 GPU-h**（8B）/ **710 GPU-h**（27B，GB200 计）；adapter 另训，**219 / 172 GPU-h**；decoder 因为复用目标层，训练成本为零。换句话说，换一个目标模型 = 重训草稿与 adapter，省不了。

### 3.3 启动

一条提示直接问：

```bash
python -m jetspec.engines.jetspec_plus_plus generate --model qwen3-8b \
  "How many positive whole-number divisors does 196 have?"
```

命令自动下载钉住的 target 与 checkpoint、选好 schedule，打印答案和吞吐（只有一条短 prompt、引擎刚起好，稳态数用 `speedup.py`）。读 prompts 文件的全格式：

```bash
python -m jetspec.engines.jetspec_plus_plus \
  --model qwen3-8b \
  --target /path/to/Qwen3-8B --drafter jspp-8b \
  --adapter jspp-8b/adapter --heads-bundle jspp-8b/calibration \
  --prompts-json /path/to/prompts.json --count 8 --tokens 2048 \
  --devices 0,1 --output-json /path/to/read.json \
  --cache-root /path/to/compiler-cache
```

只做单卡正确性或接受长度检查：仓库另有 eager 的 torch 参考路径（`bench/jetspec_plus_plus/verify.py` 与 `tau.py`，支持 `--dtype fp32` 与自回归逐 token 对比，有差异非零退出）。

### 3.4 选 schedule

`--schedule j1-r0`（8.x 卡上的 8B 默认，即 A100）/ `j1-r1`（10.x 与 27B 默认）/ `j3-r3`（27B、GB200 上的论文 Table 3 配置）；`--engine fast` 即 CUDA Graph + 融合 kernel。组合不支持时启动即报错并列出可用列表。`speedup.py --dataset gsm8k|math500|…` 与 `--schedule auto`（先各跑 4 条 prompt 选最快档）用于自测。

### 3.5 关键开关与坑位

| 项 | 作用与建议 |
|---|---|
| `--devices` | 按 `nvidia-smi` 编号给两张卡；`CUDA_VISIBLE_DEVICES` 不会重编号。被别的进程占用的卡直接被拒 |
| `--schedule` | J 是迭代轮数、R 是刷新加换锚点次数。验证越慢窗口越大：8B 的 6.2 ms 只够 J1-R1，27B 的 27.7 ms 够 J3-R3；卡型与 schedule 不匹配启动即拒 |
| `--cache-root` / `JSPP_CACHE_ROOT` | 编译缓存，首次好几分钟；**要对比两次输出必须共用同一份**，否则 token 可能对不上 |
| A100 80GB 的上下文上限 | 上下文 2,304 token 能跑，2,560 会在草稿卡 OOM（HumanEval 的 2,048 上限 prompt 会撞上）；`SSD_SHARED_GPU_KV_UTILIZATION` 无效，只能调小 `--tokens` |
| 批与温度 | 主打 batch 1、greedy；batch 2~4 是「未发布分支上的初步结果」，部署前别当承诺；`--stop-at-eos` 默认关（跑满 token 预算），`--temperature` 只作用于目标模型、草稿始终 greedy |

上线先查四件事：两卡是否 peer access、checkpoint 三件套哈希是否对上（对不上直接被拒）、schedule 与卡型是否匹配、`--cache-root` 是否共用。验收看 tok/s 与每轮「验证之外耗时」（exposed），别只看 τ。

---

## 4. 数据对比

### 4.1 口径

7 个基准（GSM8K、MATH-500、AIME25、HumanEval、MBPP、LiveCodeBench、MT-Bench）× 2 个目标（Qwen3-8B、Qwen3.8-27B）× 2 个温度（0 / 1）× 2 个验证预算（16 / 32）。块大小都是 16（1 个 anchor + 15 个草稿位）；DFlash、DSpark、Domino、JetSpec 在同 800k 序列、同配方下重训，DSpark 关掉置信度调度、所有方法固定块大小；AIME25 全 30 题、MT-Bench 80 题两轮、其余取 shuffle 后前 128 题。τ 是每轮提交 token 数（含 bonus）。系统数字：GB200、batch 1、temperature 0、预算 16（SSD 为 5）、128 条 prompt、2,048 token 上限、CUDA Graph；加速比相对同卡型的自回归。**注意 JetSpec++ 与 SSD 用两卡（分工），表里的 DSpark、DFlash 是单卡串行。**

![JetSpec++ 数据对比：暴露耗时、七基准接受长度与吞吐](images/fig3-jetspec-results.png)

> 图 3 · 数据对比（论文 Table 1、Table 3）：① 每轮的暴露耗时（验证之外）——DSpark 3.76~4.52 ms，JetSpec++ 0.61~0.77 ms，降 83~84%；② 7 个基准 × Qwen3-8B、T=0、预算 16 的 τ——DSpark 平均 6.89，J1-R1 7.50，J3-R3 8.94，逐基准都高；③ GB200 上的 tok/s 与对自回归的加速比（7.45× / 6.30× / 6.20× / 5.68×）。

图 3 有三个看点。**第一，τ 全线第一，且预算从 16 拉到 32 只涨不跌**：7 基准 × 2 温度 × 2 预算全胜；预算 32 时 JetSpec++ 两档在 7 基准两温度全涨（MATH-500、T=0：J1-R1 9.63→11.45，J3-R3 11.04→14.55），DFlash、DSpark、Domino 全跌（DSpark 9.01→8.66）——因为块内是因果注意力，多出来的 16 位不改变前 16 位的草稿。**第二，速度的大头不是多验了几个 token，而是把草稿藏了**：8B GSM8K 的 τ 只比 DSpark 多 6%（7.78 对 7.34），1.54× 的提速主要来自暴露耗时 3.76→0.61 ms；27B 是 4.46→0.71 ms，对 DSpark 1.37× / 1.31×。作为对照，SSD 同样两卡分工、也命中 95.7%，但自回归草稿每轮超时 8.51 ms、τ 只有 4.06，反而不如单卡 DSpark。**第三，代价也是实在的**：要占两张卡、要训约 3.4B 的草稿加 adapter；论文的 27B J3-R3 只在 GB200 上有配方（引擎表里 `j3-r3` 仅 10.x Arm）。

官方仓库另给了发布 checkpoint 的自测数字：A100 双卡上 Qwen3-8B、MATH-500 7.56×（AR 83.2 → 629.3 tok/s），GSM8K 在 A100 5.78× / B200 5.86×，27B 在 A100 4.18× / B200 3.44×；这些与论文的 GB200 主表不可直接比较，但说明换卡后仍站得住。项目主页另有两项论文之外的数据：DSpark、DFlash 把草稿也放上第二张卡的对照（GSM8K 744.3→774.0、MATH-500 902.1→929.3 tok/s，仍低于 JetSpec++ 的 1,148.8 / 1,361.1）；以及 NVFP4 权重加激活下 8B、MATH-500 达 4,117 tok/s。两者都只作参考。

---

## 5. 总结和启示

### 5.1 三句话

1. **病根**：草稿器依赖目标隐状态，就只能排在验证之后——τ 之外还有一本被忽略的关键路径账，8B 一轮 9.92 ms 里 3.8 ms 在等草稿。
2. **动作**：双卡流水线 + 前瞻起草（adapter 猜隐状态、复用上层的 decoder 给结果打分、批量预热 B 个结果）+ 借等待时间自修正（刷新、换锚点、Jacobi 迭代）；训练改成 token 输入、在干净前缀的块上学改写。
3. **结果**：7 基准 × 2 温度 × 2 预算全胜，8B 平均 8.94（DSpark 6.89）；GB200 双卡 1,361 tok/s、对自回归 7.45×、对 DSpark 1.54×；暴露耗时降 84%；无损由验证规则保证。

### 5.2 三条可迁移的启示

**先看加号左边。** 人人都在卷 τ，`T_draft` 却躺在 `(T_draft+T_verify)/τ` 的加号左边没动过。把一段被默认串行的等待重叠出去，可能比再抠 0.1 个 token 的接受长度更值钱——前提是延迟敏感的单请求场景，批大了窗口就不一样了。

**猜缺失的信号，而不是绕开它。** 重叠的难点是草稿器依赖尚不存在的隐状态；解法不是换掉草稿器（SSD 退回自回归），而是学一个预测器把「输入」补上，结果仍交给真实验证兜底。只预测、不替换验收规则，才拿得到无损。

**让结构跟着验收规则走。** 前缀验收 ⇒ 只修第一个分歧；自迭代 ⇒ 必须训练过「前缀干净、后缀加噪」的块，否则模型在 J1 就崩（MATH-500 上，mask 输入、全噪声训练从 5.99 掉到 1.28）；预算有限 ⇒ 优先花在离验收最近的换锚点上。这三件事和 JetSpec++ 的数字一样，都在说：优化目标要对齐真正的计分规则。
