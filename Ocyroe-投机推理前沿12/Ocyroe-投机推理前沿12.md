# 投机推理前沿 12｜Ocyroe：树验证别再用统一掩码——前缀无掩码扫描、后缀带掩码树注意力，救长上下文与并发

> **树验证常用统一掩码：前缀也算进 N×N 掩码，上下文一长（32K–40K）、并发一高（C=8），轮时间比 AR 涨得快，DominoTree / DDTree 反掉到 AR 以下。Ocyroe 把验证拆两半——前缀走无掩码 FlashAttention 扫描、N×N 后缀走带掩码树注意力，log-sum-exp 合并；训练端双头（base 按位置 + GRU 沿分支）蒸 thinking 轨迹的 top-128 软目标；服务端固定后缀计划形状、跨轮复用、进 CUDA graph。Qwen3-4B/8B/14B 上 12 基准几何平均 2.30× / 2.94× / 3.25×（对 AR），比最强基线 DSpark 高 1.11–1.25×；32K–40K 的 SWE-bench replay 仍 1.97× AR**。

沿用 DominoTree 的块 16、32 节点树：4B 的 MATH-500 τ 6.41（DominoTree 4.94、DSpark 3.88），端到端 6.58 s（AR 18.59、DSpark 7.78）；C=8 切 16 节点树达 3,094 tokens/s（比 DSpark 高 10%、DominoTree 的 2.4 倍）。

---

## 1. 解决什么痛点

### 1.1 树的验证，被统一掩码拖慢

树一次验证多条路径，接受长度比链高。但塞进一次前向时，常见做法是整段序列铺一张统一掩码：前缀（已提交历史）与 N 个树节点一起算。前缀本来全因果、无掩码，却仍进掩码矩阵，越长越浪费。

### 1.2 长上下文与并发，把树的收益吞回去

SWE-bench 历史 32K–40K 时，DominoTree / DDTree / DSpark 吞吐掉到 AR 以下，只 EAGLE-3 略好；DominoTree 轮时间最短到最长桶涨 74%（AR 26%）。C=8 时 DominoTree / DDTree 掉到 AR 附近，吞吐只涨 3.2×（Ocyroe 4.5×）；掩码/形状每轮变，进不了 CUDA graph。

### 1.3 已有的路，各占其中一段

| 路线 | 代表 | 做法 | 留下什么 |
|---|---|---|---|
| 链式草稿 | EAGLE-3、DFlash、DSpark | 草稿出一条链，目标一次因果前向验证 | 接受长度有限；长上下文/并发下验证便宜 |
| 统一掩码树 | DominoTree、DDTree | 32 节点树、一张统一 masked kernel | 前缀也被掩码；轮时间随上下文/并发涨得快，进不了 CUDA graph |
| 长上下文前缀分解 | LongSpec | 前缀无掩码扫描 + 后缀带掩码，log-sum-exp 合并 | 单头草稿、未解树/并发的训练与服务 |
| **Ocyroe** | 双头全轨迹蒸馏 + 分解验证 + paged / CUDA-graph 服务 | base + GRU 两头都蒸 top-128 软目标；前缀扫描、后缀 N×N；后缀计划形状固定、跨轮复用、只更新 page indices 与 mask bits | 只 dense Qwen3 单 GPU 验；未及 MoE 与张量并行 |
### 1.4 问题收窄一句话

能不能把树验证拆成前缀无掩码 + 后缀带掩码（精确等价），再让草稿器按 thinking 轨迹蒸得更好、服务端把固定形状的后缀计划塞进 CUDA graph，救回长上下文与并发的树？

---

## 2. 原理介绍

一句话：**双头草稿（base 按位置 + GRU 沿分支）蒸 top-128 软分布；验证把前缀 + N 节点后缀拆开算再精确合并；后缀计划固定形状跨轮复用、可进 CUDA graph**。

1. **双头草稿**：base head 只按位置打分（不看先前草稿 token），GRU head 沿分支调整；在完整轨迹上均匀采 anchor（每模型约 50,000），两头都蒸 top-128 软分布。
2. **分解验证**：树 query 对已提交前缀做无掩码 FlashAttention、后缀做带掩码树注意力，log-sum-exp 合并——与统一 masked attention 等价；祖先约束只在 N×N 后缀内。paged 下后缀计划形状固定、跨轮复用，只改 page indices 与 mask bits。
3. **可移植**：不重训草稿器直接换验证器——MATH-500 上 DominoTree +8.4%、DDTree +6.3%、EAGLE-3（树）+0.8%。
4. **训练要点**：完整 thinking 轨迹贡献最大；top-128 软目标 + 固定 λ 优于 one-hot + annealed λ；收敛后 top-1 shortlist 漏 20.1% → 14.9%、≥0.8 路径被剪 8.8% → 5.1%、剪枝树期望接受 4.72 → 5.79。
5. **无损**：分解验证与统一 masked attention 等价；动态形状与 CUDA-graph 测试中注意力输出按位相同。

![Ocyroe 原理总览：统一掩码的账、三层改动、三笔明细](images/fig1-ocyroe-overview.png)

> 图 1 · ① 病根：统一掩码把前缀也算进掩码；32K–40K 轮时间涨 74%、AR 只涨 26%。② 三层：双头软蒸馏 → 拆分验证（前缀扫描 + 后缀 N×N + log-sum-exp）→ paged 计划复用 / CUDA graph。③ 三笔账：分解验证 ≥16K +18%、16K–32K +42%、32K–40K +65%；双头 + 分解吞吐 +38.5%。数字取自 Table 2 / 10 / 11、Figure 3–4。

**为什么前缀可以无掩码**：前缀内部是普通因果注意力，对所有树 query 一样，树内祖先约束只在后缀 N 个节点。前缀单独做一次无掩码 FlashAttention 扫描，再与后缀带掩码结果 log-sum-exp 合并——数学等价，前缀那段从掩码路径变回标准注意力。

**为什么分解救长上下文**：前缀随上下文线性涨，统一掩码把它也塞进掩码路径，开销更陡。1,089 call 的 SWE-bench 子集固定草稿：分解增益 <16K 18%、16K–32K 42%、32K–40K **65%**；轮时间增长限在 28%（AR 26%、统一掩码 74%）。

**为什么要双头 + 全轨迹蒸馏**：单靠 base head 会漏分支依赖，GRU head 沿分支补上；完整 thinking 轨迹上采 anchor，让草稿器见过长推理的重复结构与中间结论——只蒸 thinking 贡献最大，soft targets + 固定 λ 的 τ 6.41 对 one-hot 6.03。

![结构与消融：双头怎么蒸、分解怎么合、每个部件值多少](images/fig2-ocyroe-mechanism.png)

> 图 2 · ① 双头：base head（按位置）+ GRU head（沿分支）都蒸 top-128 软目标；50,000 anchor/模型。② 分解验证：前缀无掩码扫描 + 后缀 N×N 带掩码 + log-sum-exp 合并。③ 消融（4B MATH-500）：Full τ 6.41、轮 9.95 ms、644.3 tok/s；去蒸馏 4.95；去分解 6.44；都去（DominoTree）4.94 / 10.61 ms / 465.2 → 吞吐 +38.5%。数字取自 Table 2–3、10–11。

---

## 3. 数据对比

### 3.1 口径

- **指标**：对纯自回归的加速比、平均接受长度 τ、端到端延迟与 TTFT、任务准确率；并发为 C 个请求在飞、300 秒窗口稳态吞吐。
- **设置**：Qwen3-4B / 8B / 14B，thinking、T=1.0、生成到 EOS 或上下文上限；另评 4B non-thinking；单张 H100、BF16、SGLang。
- **基准**：12 个——MATH-500、AIME 2024/2025、GPQA-Diamond、LiveCodeBench-v6、SWE-bench Verified（官方 agent 历史 replay）+ 6 个 Spec-Bench 类（含 MT-Bench）。
- **对比**：AR、EAGLE-3、DFlash、Domino、DominoTree、DDTree、DSpark；沿用 DominoTree 的块 16、32 节点树；4B/8B 从 Domino 初始化、14B 从 DFlash，top-128 软目标训练。

![Ocyroe 数据对比：12 基准几何平均、延迟、长上下文、并发](images/fig3-ocyroe-results.png)

> 图 3 · ① 12 基准几何平均加速比：2.30× / 2.94× / 3.25×（4B / 8B / 14B 对 AR），比 DSpark 高 1.11–1.25×。② MATH-500 端到端延迟：4B 6.58 s（AR 18.59、DSpark 7.78）、8B 8.98 s、14B 11.22 s。③ SWE-bench replay（4B）：32K–40K Ocyroe 1.97× AR（DominoTree 掉到 AR 以下）。④ 并发 C=1→8：Ocyroe 3,094 tok/s（16 节点）对 DSpark 2,809、DominoTree 1,280。数字取自 Table 1–6、12。

图 3 有三个看点。**第一，36 个「模型 × 基准」格子里 τ 全最高、34 个加速比最高**：12 基准几何平均 2.30× / 2.94× / 3.25×，比 DSpark 高 1.11–1.25×；DominoTree 在 24 个设置里 22 个比 DSpark 慢、DDTree 36 个全慢。规模越大领先越多：MATH-500 对 DSpark 4B 1.19× → 8B 1.32× → 14B 1.40×；对 DominoTree 同架构同树预算，4B/8B 的 τ 高约 20%、速度高 28–32%。

**第二，延迟与长上下文是分水岭**：MATH-500 端到端延迟比 AR 低 65%–76%、比 DSpark 低 15%–26%，TTFT 接近 AR（4B 16.61 对 14.07 ms）；SWE-bench replay（4B）32K–40K 桶仍 1.97× AR、比该桶最快的 EAGLE-3 快 1.48×，最长桶 τ 保持 4.4 以上（DominoTree 掉到 3.1）。

**第三，并发下树才不掉**：C=8 时 DominoTree / DDTree 掉到 AR 附近、吞吐只涨 3.2×，Ocyroe 涨 4.5×；C=1–2 用 32 节点树领先、C=4 与 16 节点打平、C=8 变 compute-bound 切 16 节点树，3,094 tokens/s（比 DSpark 高 10%、DominoTree 的 2.4 倍）。thinking 草稿用到 non-thinking 留 96% 加速、反损 17%。边界：只 dense Qwen3 单卡，未及 MoE 与张量并行。

---

## 4. 总结和启示

### 4.1 三句话

1. **病根**：统一掩码把前缀也算进掩码路径，上下文一长、batch 一大轮时间压过 AR；后缀形状每轮变，进不了 CUDA graph；单头草稿提案受限。
2. **动作**：双头（base + GRU）蒸 thinking 轨迹 top-128 软目标；验证拆成「前缀无掩码扫描 + 后缀 N×N 带掩码 + log-sum-exp 合并」；后缀计划固定形状跨轮复用、可进 CUDA graph。
3. **结果**：12 基准几何平均 2.30× / 2.94× / 3.25×，比 DSpark 高 1.11–1.25×；32K–40K 的 SWE-bench replay 1.97×、比最快基线快 1.48×；C=8 并发 3,094 tok/s；4B 延迟比 AR 低 65%。

### 4.2 三条可迁移的启示

**树的验证贵在「把前缀也当掩码」**。前缀本来全因果、跟树无关；挪到无掩码 FlashAttention，后缀才走 N×N 带掩码，log-sum-exp 拼起两段贡献，工程上把前缀从掩码路径变回标准 FlashAttention。收益随上下文放大（<16K 18% → 32K–40K 65%）。

**固定形状的服务计划，是树进 CUDA graph 的门票**。给定树预算，形状定死、跨轮复用，每轮只改 page indices 与 mask bits——树从「每轮重排」变成「固定计划 + 小改」。并发下收益（C=8 时 3,094 对 1,280）几乎全来自这里；不解决，树在批量服务里一定输给链。

**草稿器要与服务的瓶颈对齐训练**。双头软蒸馏打「接受长度」，分解验证打「轮时间」——4B MATH-500 上 τ 6.41 对 4.94 与轮时间 9.95 ms 对 10.61 ms 合起来就是 644.3 对 465.2 tok/s（+38.5%）。只改训练或只改验证都拿不到这个乘积。
