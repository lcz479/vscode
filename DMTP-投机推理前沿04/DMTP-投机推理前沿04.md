# 投机推理前沿 04｜DMTP：让预训练好的首 token 接上并行的后半块

> **验证按前缀接受 ⇒ 首 token 被拒，后面 6 个写得再好也作废。DMTP 让原生 MTP 只走一步出 T1 与它的隐状态，DFlash 带着 T1 并行出 T2–T7**。

块扩散草稿器（DFlash 一类）一次前向吐 7 个候选，最关键的 T1 却来自无条件的预测：验证按前缀接受，T1 一被拒，后 6 位全部作废。原生 MTP 与目标预训练共训，首 token 更准、域覆盖更广，但要写满块就得串行多步。DMTP 各取一半：冻结的 MTP 只走一步给出 T1 与隐状态，零初始化 rank-256 残差只加在 T1 的嵌入上，DFlash 以 `[A, T1, MASK×6]` 双 anchor 并行出 T2–T7。首 token 准确率打平时，仅「把 T2 推上首位」的位移就值 +5.97%～+9.90%。Qwen3.6-35B-A3B 上接受长度比 DFlash 高 10.68%～28.25%、九项全超 4 步原生 MTP，B32 吞吐高 17.10%～23.75%；Qwen3.8-Next 续训即 +5.28%～16.76%，每轮只多 0.40–0.55 ms。

---

## 1. 解决什么痛点

### 1.1 首 token 是乘数

每轮起草 K 个候选、目标按前缀接受。设 `s_i = Pr(N ≥ i)`，平均每轮前进 `τ = 1 + Σ_{i=1}^{K} s_i`，而 `s_i = c_1·c_2···c_i`（`c_i` 为逐位条件接受率）。`c₁` 乘在每一项上：T1 被拒，后 6 位连被检验的机会都没有——「T1 准不准」与「T2–T7 在 T1 已采样下准不准」是两个独立目标。

### 1.2 并行块的两个短板：首 token 与 OOD

DFlash 把 7 个位置在一次双向前向里同时填，便宜，但 T1 也只能靠 SFT 的有限数据学。独立测（同批 35B prompt、T=1）：原生 MTP 的 T1 接受率稳定高 10.50–14.43 pp（Code 82.32% 对 71.00%、Agent 90.17% 对 79.53%）；OOD 上更刺眼——语料偏数学/代码，DFlash 在 HumanEval 有 90.47%，Alpaca 只剩 66.86%。

原生 MTP 短板在多步串行：摊薄延迟 `(T_verify + m·T_mtp + T_dflash) / L(m)`，每多一步加 `T_mtp ≈ 0.50–0.56 ms`，而 `L(m)` 的边际增量递减——把块交给 MTP 写完，越写越亏。

### 1.3 已有的三条路，都绕开了这一格

| 路线 | 代表 | 做法 | 留下什么 |
|---|---|---|---|
| 块内改进 | DFlash2（局部卷积 + selector）、Domino（GRU 精修头）、DSpark（Markov head）、XPress（因果偏置 + Jacobi 迭代） | 补 T2–T7 的依赖，压后位衰减 | 首 token 仍是 SFT 学的；OOD 不解决 |
| 多步原生 MTP | 4/1/5 序列起草（4 步串行、top-1、验证 5 个） | 首 token 强、域广 | K 步串行，K 越大越亏；无并行部分 |
| 改造 MTP 变并行 | 把 MTP 层改成 DFlash 式块起草器 | 想一次拿到预训练能力 | 初步实验：T1 掉、收敛差 |
| 只做接力 | **DMTP** | MTP 一步出 T1 + 隐状态，DFlash 双 anchor 并行出剩下 6 个 | 每轮多 0.40–0.55 ms；要求 target 带原生 MTP |

第三条路值得记一笔：MTP 层是按「从 target hidden 顺着前一个 token 推一步」学的，拆进双向前向块里等于让它做没被预训练过的事——能力没丢，用错了地方。

### 1.4 问题收窄一句话

能不能只让原生 MTP 走一步——只负责首 token——把剩下 6 位交给以具体 T1 为条件的并行块，同时让 `h_mtp` 以近零代价进入这个块？

---

## 2. 原理介绍

一句话：**冻结的原生 MTP 只走一步出 T1 与 `h_mtp`，一个零初始化残差把 `h_mtp` 加进 T1 的嵌入，DFlash 带着 `[A, T1, MASK×6]` 一次并行出剩下 6 个**。

1. **MTP 一步**：输入 anchor `A = x_a` 与对齐的 target hidden，产出 `h_mtp` 与 T1。`h_mtp` 是预测 T1 时的 pre-logit 隐状态，不是消费 T1 之后第二次前馈的输出；并且只走这一步（m=1）。
2. **T1 槽残差**：`Δ = W_up W_down RMSNorm(sg(h_mtp))`，`W_up` 初始为 0、瓶颈 rank 256，只加到 T1 槽：`Z = [E(A), E(T1)+Δ, E(MASK), …, E(MASK)]`。A 与 6 个 MASK 的嵌入、target-context 的 KV 投影、token 槽数都不变。
3. **双 anchor**：T1 直接放进 DFlash 的输入，块从「预测 T1…T7」变成「预测 T2…T7」——T2 占原来 T1 的位。
4. **并行起草**：DFlash 一次双向前向出 T2–T7 的 logits；可与 DFlash2 的块内混合、path selector 叠加，因为改的只是喂进去的输入。
5. **一次验证**：7 个候选一次前向，按前缀接受 + 1 个修正/bonus token；验证规则、KV 接口不变。
6. **只训一处**：target 与 MTP 冻结，只更新 DFlash 主干、残差适配器（以及 DFlash2 的 selector 与块内混合）。

![DMTP 原理总览：首 token 是乘数、MTP 一步 + 残差注入 + 双 anchor 并行、三个卖点](images/fig1-dmtp-overview.png)

> 图 1 · ① 病根：验证按前缀接受，`c₁` 是乘数，T1 被拒整块作废；右框交代两条路的缺口（DFlash/DFlash2 并行但 T1 弱、OOD 掉；原生 MTP 首 token 强但要串行 0.50–0.56 ms/步）与 DMTP 的分工；② DMTP 一步：MTP 出 T1 与 `h_mtp`、rank-256 残差只加 T1 槽、DFlash 以 `[A, T1, MASK×6]` 并行出 T2–T7、target 验证 7 个，下方给出原 DFlash 与 DMTP 的输入槽位对照；③ 三个卖点各自对应的对照数字。示意不按比例，数字取自论文及附录。

**残差为什么只加 T1 槽、还保留 A**。六个接口的对照（8 条 Code，单 anchor）：只给离散 T1 是 3.7574，残差加到 T1 是 3.8492（+2.44%），全量融合 3.9480（+5.07%），残差广播到 6 个 MASK 仅 3.8318（+1.98%），折进或换掉 target KV 都掉（−1.65% / −5.60%）——`h_mtp` 是一步的局部状态，补的是 KV 之外的近邻信息，不是替代品。保留 A 是另一维度：T1 残差下双 anchor `[A, T1, MASK×6]` 比单 anchor 在 Code / Math / MT-Bench 高 +3.41% / +4.31% / +2.10%，全融合下两者互有胜负——故默认取双 anchor + 零初始化残差。零初始化让训练从 `E(T1)` 起步、`W_down` 初始梯度为零，前期残差被瓶颈压住不推歪预训练表示，也让续训现成 checkpoint 天然可行。

**位移单独值多少**。最干净的对照：在原生 MTP 首 token 只领先 1–2 pp 的模型（Qwen3.7-Turbo）上做累积消融——只换 T1 不重训三升一降（Long-horizon −0.0107），只注入隐状态 +0.0163～+0.0703，把 T1 当输入、块后移一位则跳 +0.2600～+0.3657 tokens（Hidden-only 之上 +5.97%～+9.90%）。原因：T2 落进 DFlash 原来 T1 的位，`T_i` 距已知前缀近 `i−1` 步；训练上，权重最高的早期槽从「学 T1」变成「学 T2–T7」。

**训练**。三种配方共享同一接口，差别只在冻结谁。默认配方（冻结 MTP）：teacher forcing 下 T1 槽喂真值 `x_{a+1}`，`h_mtp` 截断梯度，只对 6 个续写位置算位置衰减交叉熵

`L_tail = −Σ_{i=2}^{7} α_i log q_{θ,i}(x_{a+i} ∣ x_{≤a}, x_{a+1})`，T1 槽不设损失；离线 SFT 喂真值 T1、推理用 MTP 提的 T1，与 DFlash 本来的「训练见记录前缀、推理见生成前缀」是同一类 off-policy 错位。

从零训与续训：`Δ=0` 起、KV 接口不变，既可从零训（与 DFlash2 同主干、同超参、同数据），也可从现成 DFlash / DFlash2 checkpoint 初始化，只微调 draft 层、selector 与残差适配器。联合 SFT（专域）：通用 MTP 头到专域可能不如域内微调的草稿器，故把 MTP 头一起放开、与 DFlash2 一起训（K=8）：目标换成对齐拒绝采样接受率的对数重叠损失 `ℓ_LogTV(p, q) = −log(max(Σ_v min(p(v), q(v)), 1e−6))`，对 8 位求和，带 selector 的位置另加 top-16 支撑 `S_i` 上的 forward KL：

`L = Σ_{i=1}^{8} w_i ℓ_LogTV(p_i, q_i) + Σ_{i=2}^{8} v_i KL(p̄_i^{S_i} ‖ s_i^{S_i})`，`w_i ∝ exp(−(i−1)/4)`、`v_i ∝ exp(−(i−2)/4)`。

要点是 `h_mtp` 仍 detach：i=1 的 LogTV 监督 MTP，续写与 selector 的梯度不回传 MTP——两个目标各自干净。

![接口与消融：残差怎么进 T1 槽、位移为什么单独值钱、h_mtp 往哪里放才不掉](images/fig2-dmtp-ablation.png)

> 图 2 · A 残差支路：`h_mtp` → RMSNorm → rank-256 瓶颈 → 零初始化上投影 → 加回 `E(T1)`，并列出发布 checkpoint 的两种参数化（27B 带 SiLU、120B 拼接后线性）与训练侧五种 conditioning 配置；B 位移消融（Qwen3.7-Turbo，含修正/bonus token）：DFlash / +MTP first / Hidden-only / Hidden+T1 四列与位移增益；C 注入方式消融（8 条 Code，K=7）与单、双 anchor 对照。数字取自论文 Table 3 / Table 7 / Table 14 / Table 15 与附录 B.2。

## 3. 数据对比

### 3.1 口径

- **指标**：按验证轮聚合（per-verify）的接受长度 `τ = 1 + Σ_j j·H_j / Σ_j H_j`，含目标的修正/bonus token；逐位曲线是累积接受 `Pr(N ≥ i)`（不含 bonus）。主表 DFlash / DFlash2 / DMTP 都是 K=7；原生 MTP 基线是 4/1/5 配置（4 步串行、top-1、验证 5 个，K=4）——因为引擎里 3 步 MTP 的起草延迟≈5 层 DFlash，DMTP 多加 1 步 MTP 正好与 4 步串行对齐预算。
- **协议**：35B 长上下文、27B original-OPB 短上下文、四卡吞吐用 target-only sampling；27B regen-OPB（思考）、3.8-Next checkpoint 适配、联合 SFT 用 exact rejection sampling。T=1.0；长上下 128K 输入 / 64K 输出，短上下 4K / 1024；TP4、并发上限 32。
- **模型与训练**：35B 从头训（32K SFT 数据约 250K 序列、以 Agent 与 Long-horizon 轨迹为主、3 epochs，K=7）；27B 公开短上下文（5 层 draft、动态 pack 2K、global batch 128、8 卡 BF16、3 epochs）；3.8-Next 从 DFlash2 checkpoint 续训（128K SFT、与基线同量更新）；联合 SFT 用 K=8、255 请求、concurrency 32。每块内 DFlash / DFlash2 / DMTP 共用同一 target、同一主干、同一数据与预算。
- **吞吐**：SGLang、TP4、Qwen3.6-35B-A3B、target-only；B32 为主参考（同节点背靠背、64 条相同请求、28K 输出上限、262,144 token 服务器上下文池、跑间清 KV 但保留 run 内前缀复用）。

![DMTP 数据对比：九负载接受长度、首 token 接受率、B32 吞吐与 batch 扫描、每轮延迟拆账](images/fig3-dmtp-results.png)

> 图 3 · ① 35B 长上下文九负载 τ（Native MTP / DFlash / DMTP 三柱，柱顶为 DMTP 对 DFlash 的提升）与另两个模型的关键区间；② 首 token 接受率（左 35B 闭环六负载、右 27B 短上下文五基准，橙色上条 DFlash、绿色下条 DMTP，右列为 pp 增益）；③ B32 吞吐三负载（Code 5,527 → 6,564、Math 6,054 → 7,090、Agent 1,017 → 1,258 tok/s）与 B2–B32 扫描表；④ 每轮延迟拆账（Code 8.915 → 9.318 ms、SWE 9.645 → 10.195 ms）。数字取自论文 Figure 6、Table 1 / Table 3 / Table 8 / Table 9 与附录 B.2 / B.7。

图 3 有三个看点。**第一，赢的是结构不是某张表**：35B 九负载逐格第一，对 DFlash +10.68%～28.25%（SWE +28.2% 最大、Long-horizon +10.7% 最小），九项都超 4 步原生 MTP；换模型与训练方式仍成立——27B regen-OPB（RS、思考）对 DFlash2 +4.45%～35.64%、对 4 步原生 MTP +13.54%～32.92%，held-out 的 Agent +22.71%、SWE +34.69%、Long-horizon +35.64%（训练数据里没有 Agent 轨迹）；3.8-Next 只做 checkpoint 适配就拿到 +5.28%～16.76%。没赢的也别漏：3.8-Next 的 General（2.7944 对 2.8158）与 Search（3.1454 对 3.2090）还略低于 4 步原生 MTP——适配的更新量很小，这两格没追平。

**第二，增益有两个来源，不能只记首 token 的功劳**：闭环 rollout 里 T1 接受率抬 5.43–12.46 pp（Code 71.00 → 81.81、SWE 59.33 → 71.79），27B 短上下文上 Alpaca 66.86 → 83.45、MT-Bench 67.27 → 83.23——越 OOD 抬得越多，正是预训练信号补了 SFT 覆盖不到的域。另一半来自位移：在 DFlash2 CPT 已与原生 MTP 打平或略高的起点上只做适配，DMTP 仍在 T2–T8 的 42 格全胜；联合 SFT 只带来 T1 +1.38 pp、τ +2.46%（延长训练到 +3.63%）——一冷一热的对照说明两者是互补的瓶颈，不是一回事。顺带：T2 的条件接受率抬 3.82–8.34 pp（它现在是 DFlash 的第一个预测位），总验证轮数在五个负载上少 15%–24%。

**第三，端到端与延迟都算得过来，但要看在什么 batch**：B32 下三负载吞吐对 DFlash +18.77% / +17.10% / +23.75%，对 4 步原生 MTP +12.97% / +13.28% / +19.42%；Code 与 Math 在 B2–B32 每档领先（对 DFlash +11.0%～+22.7%）。Agent 是例外：prompt 极长、动作输出短，B≤4 时 prefill 与调度把收益摊掉（B2 535.73 → 536.03、B4 567.68 → 564.22 略降），B8 才拉开（562.09 → 812.00，+44.5%），B16 +21.09%、B32 +23.75%。每轮 0.403 / 0.550 ms（+4.52% / +5.70%）在 B32 的 9.3 ms 级验证面前不到 6%；新增开销里全词表 LM head 占约一半（0.27–0.29 ms）——为一个 token 读整个词表，也是论文列的第一条改进方向（低秩筛选 + 精确重算，或草稿侧 LM-head 量化）。

---

## 4. 总结和启示

### 4.1 三句话

1. **病根**：`τ = 1 + Σ s_i`，`s_i = c_1···c_i`，首 token 是乘数；并行块把 T1 交给 SFT 学（比预训练共训的原生 MTP 低 10.50–14.43 pp，OOD 上更明显），而原生 MTP 把首 token 做好要付串行代价。
2. **动作**：MTP 只走一步出 T1 与 `h_mtp`，零初始化 rank-256 残差只加 T1 槽，DFlash 以 `[A, T1, MASK×6]` 双 anchor 并行出 T2–T7；训练只动草稿器与适配器，`h_mtp` 始终 detach，专域再用 LogTV 把 MTP 头一起放开。
3. **结果**：35B 九负载对 DFlash +10.68%～28.25%（九项全超 4 步原生 MTP），27B 对 DFlash2 最高 +35.64%，3.8-Next 续训 +5.28%～16.76%，B32 吞吐 +17.10%～23.75%，每轮只多 0.40–0.55 ms。

### 4.2 三条可迁移的启示

**把预训练能力放在信噪比最高、也最贵的一格**。03 篇的 XPress 是「在相同的候选里补因果、重排一遍」，DMTP 是「换一个更强的首 token 来源」——两者都承认并行块本身的分布已经够用，改的是最上游的那个条件。对任何「一次生成多个互相依赖的输出」的系统，都值得先问：验证/打分是从左到右、还是全体一起？若是前者，第一个位置就该由与打分器对齐得最好的那个模块来出。

**只让强模块付一次成本**。m=1 不是妥协，而是把 `m·T_mtp` 从「每块都付」压成「每块付一次」，同时把 `L(m)` 的边际收益递减这件事规避掉。多步 MTP 的每次前馈都在关键路径上，而并行块的成本基本与块长无关——把两者拼起来时，串行的那部分只应出现在它最值钱的那一次。

**接口要小到能到处插**。DMTP 只改了一件事：喂给草稿器的块输入多了一个具体 token、它的嵌入多了一个 Δ=0 起步的残差。三个「不动」——两个 backbone 不动、target-context KV 接口不动、验证规则不动——换来了三件事：与 DFlash2 的块内改进正交（叠上去再涨）；能从现成 checkpoint 续训（`Δ=0` 时与旧模型严格兼容）；在引擎里只是一个开关加匹配的 checkpoint。工程上的可组合性，几乎全靠接口的克制。
