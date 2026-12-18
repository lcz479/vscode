# 投机推理前沿 03｜XPress：草稿不动，只修它的分布

> **块扩散草稿器逐位取边际，拼出的块不通；XPress 只给草稿自己的 logits 加一个因果偏置，再用 K 轮并行迭代解出块内的相互依赖**

块扩散草稿器（dFlash 一类）一次前向吐整块，省掉了串行起草，却丢了块内因果：每位都从自己的边际分布独立采样，选第 k 位时看不到第 k−1 位选了什么，拼出的块逐词合理、连起来却不成立（「she are」），而目标按前缀逐位验收，第一个不一致就停。已有的两条路都不便宜：树方法把候选展成树、用召回对冲非因果，稀疏树注意力贵、大 batch 下增益退得快；因果头（Domino 的 GRU、DSpark 的 Markov head）要 B−1 步串行，且只看前一位 token，看不到整块与草稿隐状态。XPress 走第三条：不改草稿器、不加树，给草稿的 base logits 加一个由草稿隐状态、整块均值与前一位 token 算出的因果偏置，块内依赖靠 Jacobi 迭代并行解——每轮整块一次前向，几轮就收敛到串行贪心的不动点。在 Qwen3-8B + dFlash 块 16 草稿器上，七基准平均接受长度从 6.25 提到 8.02（+29%，最高 +56%），单请求吞吐相对自回归均值 6.2×，对 dFlash 的增益 T=0 为 1.29×、T=1 为 1.46×；精修器加 80.5M 参数，K=4 时每块 379 µs，比 15 步串行的 Markov 头快 1.6×。

---

## 1. 解决什么痛点

### 1.1 一条绕不开的账：τ 与起草成本

投机解码每轮耗时 `L = (T_draft + T_verify) / τ`。块扩散草稿器把 `T_draft` 压到一次并行前向（与块长几乎无关），τ 却上不去：16 个位置是一次双向前向同时填的，谁也不知道谁。草稿便宜了，目标模型的验证却被摊到更少的 token 上。

### 1.2 边际之病：逐位都合理，整块不成立

块扩散草稿器给每位出的不是条件分布 `p(x_k | c, x_<k)`，而是只看已验前缀 c 的边际 `q_k(x_k | c) = softmax(ℓ_k)`；整块提议是 `∏ q_k`，目标却按 `∏ p(x_k | c, x_<k)` 逐位验收。两者对不上，就出现「she are」这类块：每个词单独看都对，连起来不通。前缀验证第一个错位之后的 token 一律作废，τ 的上限由第一个错位定；T=1 时更糟，dFlash 的平均加速比从 4.9× 掉到 3.6×。

### 1.3 已有的两条路，各有各的价钱

| 路线 | 代表 | 做法 | 代价 |
|---|---|---|---|
| 候选树 | PRESTO、DDTree、JetSpec | 每位的 top-k 展成树，一次验证整棵树选最长接受路径 | 用召回对冲非因果；稀疏树注意力贵；树跨几十上百 token，大 batch 下不再免费 |
| 串行因果头 | Domino（GRU）、DSpark（Markov head） | 从左到右走一遍块，每位加一个依赖前驱的 logit 纠正 | B−1 步必须按序，600 µs 级；Markov head 只看前一位 token id |
| **只修分布** | **XPress** | 不改草稿、不建树、不改验证，给草稿 logits 加因果偏置、并行解 | 多 80.5M 参数与 K 轮轻量前向（每轮 +75 µs） |

第三条路能成立，靠的是一个已被验证的事实：扩散草稿器每位 top-k 候选里**常常已经含正确 token**——缺的不是候选，而是在那一小撮里挑对的因果信息。于是问题从「重新预测 token」收窄成「在已有候选里重排」。

### 1.4 问题收窄成一句话

能不能给草稿的 logits 加一个**因果的**逐位偏置，让位置 k 的分布真正依赖前缀 x_<k，同时不把块重新变成 B−1 步串行？

---

## 2. 原理介绍

一句话：**草稿照旧出整块，精修器给每位加一个只看前缀的偏置，块内依赖用 K 轮并行迭代解出来。**

1. **草稿（不动）**：块扩散草稿器一次并行前向，给 16 个位置（1 个 anchor + 15 个草稿位）出隐状态 `h_k` 与 base logits `s_k`（由共享的目标 LM head 读出）。K=0 就是裸草稿器。
2. **Fuse 三路输入**：精修器吃三样东西——逐位隐状态 `h_k`、整块隐状态均值 `g = (1/B)Σ h_j`、前一位 token 的嵌入 `W_e[x_{k−1}]`（x_0 是固定 anchor）。三路各降到低秩 r=256 再拼接，由 `W_in` 压回 r 维：`a_k = W_in[W_h h_k ‖ W_g g ‖ W_e[x_{k−1}]]`。
3. **Mix 因果混合**：每个通道一张 B×B 的**严格下三角**矩阵 `L⁽ᵈ⁾`，位置 k 只聚合 j≤k：`c⁽ᵈ⁾ = (I_B + L⁽ᵈ⁾) a⁽ᵈ⁾`。它是固定的三角组合，不是算出来的注意力；L 只依赖偏移 k−j 时退化为核宽 B 的因果 depthwise conv1d，放开到 (k, j) 即位置相关混合，参数同为 O(rB²)。
4. **Trans + Read**：`z_k = c_k + W₂ σ(W₁ c_k)` 是 r→2r→r 的残差 SwiGLU，只做逐位非线性；`δ_k = W_r z_k ∈ R^V` 读出词表上的加性偏置，`ℓ_k = s_k + δ_k`，`p^r_k(·|x_<k, h_1:B) = softmax(ℓ_k)`。**加性**意味着不改写草稿器自己的输出，只重排它已偏爱的候选。
5. **为什么因果（Prop. 1）**：Fuse 只读 `x_{k−1}`，Mix 只聚 j≤k，Trans/Read 逐位——`δ_k` 对 token 只经前缀 `x_<k`，对隐状态只经 `(h_k, g)`；整块按 `∏ p^r_k(x_k | x_<k, h_1:B)` 自回归分解，补回了草稿边际缺的路径条件结构。
6. **为什么便宜**：除两张词表矩阵 `W_e`、`W_r`（各 38.9M）外全在 r=256 的瓶颈里，因果核仅 2.8M；Fuse 与 Mix 都是线性的，推理时可折叠成一次矩阵乘（`c_k = Σ_{j≤k} M_{k,j} ã_j`，`M_{k,j}` 加载时预计算一次）；h 与 g 跨轮不变，隐状态缓存只算一次。

![XPress 原理总览：边际之病、加性因果偏置、K 轮并行精修](images/fig1-xpress-overview.png)

> 图 1 · ① 病根：dFlash 式块扩散草稿器逐位取边际（`∏ q_k`），目标按前缀验收（`∏ p`），「she are」这类块在第 1 个错位就断；② XPress 一步：草稿器原样不动，精修器三路输入 → Fuse → Mix（下三角）→ SwiGLU → Read 出逐位偏置 `δ_k`，加到 base logits 上；③ 同一块的两种填法：15 步串行（Markov head 601 µs）对比 K 轮整块并行（每轮 +75 µs）。示意不按比例，数字取自论文 Table 3 与项目仓库。

**Jacobi 并行精修（Alg. 1）**。照因果混合器左到右逐位解，就退回 B−1 步串行。XPress 改成不动点迭代：以草稿逐位 argmax 作种子 `Y⁽⁰⁾`，每轮把整块当前猜测 `Y⁽ʲ⁾` 一次喂回精修器（位置 k 只看 y_<k），整块出全部 `δ_k`，再整块并行取 argmax `yₖ⁽ʲ⁺¹⁾ = argmax_v (s_k + δ_k)_v`。**Prop. 2** 给了保证：h、g 跨轮固定、anchor 固定、argmax 有唯一破平规则 ⇒ 从任意种子出发，`yₖ⁽ʲ⁾ = y*ₖ` 对所有 j ≥ k 成立，至多 B 轮到达逐位串行贪心的不动点，且唯一。直观上每轮钉住一个前导位置，稳定性从 anchor 向右扩散；草稿的种子已接近，很多位置同时定下来，所以 K≈6~7 轮就追平 15 步串行，K=4 已在每个基准追平或超过 Markov head。K 并非越大越好：接受前缀已越过已定区域时，多一轮可能覆写一个尚未收敛、碰巧命中的尾部 token，τ 会小幅非单调（LiveCodeBench 可见）。T>0 时 argmax 换成 Gumbel-max 采样，噪声每块只抽一次、各轮共用，最后一代分布交验证器做拒绝采样——K≥1 都无损。

![XPress 精修器内部与参数账](images/fig2-xpress-refiner.png)

> 图 2 · A 五步：Fuse 三路降到 r、Mix 严格下三角、Trans 的 SwiGLU、Read 读出偏置，加回 base logits；B 为什么因果：16×16 的下三角网格，位置 12 只看 j≤12，Toeplitz 时退化为因果 depthwise conv1d；C 为什么便宜：Fuse+Mix 折叠成一次矩阵乘；D 参数账：80.5M 总量里 96% 是两张词表矩阵，因果核 2.8M。

**训练。**精修器与已共适应的草稿器共训，监督来自真值 token 与冻结目标的预测，逐位损失是两项加权和：

`L(p) = Σ_k w_k [ α_ce(−log p_k(x*_k)) + α_ℓ1 ‖p_k − pt_k‖₁ ]`，`w_k = exp(−(k−1)/γ)` 强调靠前位置（验证在一个位置失败，后面全部作废）。

ℓ1 项为什么必须有：投机采样下，从 p 采出的 token 被目标 pt 接受的概率是 `Σ_x min(p, pt) = 1 − TV(p, pt)`，故 `‖p_k − pt_k‖₁ = 2·TV = 2(1 − accept rate_k)`——最小化到目标的 TV 距离就是最大化接受率。交叉熵把精修器指向正确 token，TV 项按验收规则塑形分布。总目标再加两项：`L_total = L(p^r) + λ L(p^b) + β L(p̂^r)`，`L(p^b)` 锚住共训的草稿器（Jacobi 从它的预测出发，种子不能坏），`L(p̂^r)` 是**一致性项**——再用草稿 `argmax(p^b)` 作 token 输入跑一次精修器前向，对它施加同样两项损失，补上 teacher-forcing 与实际自条件输入之间的错位。超参：AdamW、lr 6×10⁻⁴、块 16；一致性项 0.3，锚项从 0.6 退火到 0.2 下限。

---

## 3. 服务部署

**XPress 已合进 vLLM 上游**（2026-10-22，晚于 v0.32.0），方法名仍是 `dflash`——它是挂在 dFlash 草稿器上的精修头，草稿配置声明了它就自动启用；正式版之前装 nightly/main。仓库另给了自搭走法（`vllm_xpress/`，~48 行注册 patch + 设置脚本）与 HF 评测栈。

### 3.1 环境与权重

- **评测栈**：Python 3.11、`torch==2.11.0+cu129`、`transformers==5.6.0` 等（`requirements.txt` 锁版本）；flash-attn 可选，缺了自动回退 SDPA（论文数字即 SDPA 测的）；首次运行编 Triton/inductor 内核约 5 分钟；评测用单张 **H200**。
- **训练**：论文用 **32 张 H100** 训每个设置；checkpoint 在 Hugging Face 上有发布：`Qwen3-8B-XPress-b16`、`Qwen3-8B-Markov-b16`（另有 4B 与 Gemma-4 版本），按 repo id 自动下载。
- **目标与草稿**：目标 `Qwen/Qwen3-8B`（非思考模式），草稿器 `z-lab/Qwen3-8B-DFlash-b16`；块 16，所以 `num_speculative_tokens` 是 15。

### 3.2 启动（上游 vLLM）

```bash
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{"model": "<org>/Qwen3-8B-XPress-b16",
                         "method": "dflash",
                         "num_speculative_tokens": 15}'
```

`<org>` 是发布这些权重的 Hugging Face 命名空间，完整 repo id 见仓库 README；`config.json` 自带 `xpress_topc`（默认 512，只重排草稿 top-C 候选）与 `xpress_num_passes`（默认 6），不改也能跑。

### 3.3 复现论文数字（自搭评测）

```bash
./bench_fair_fast.sh gsm8k        # T=0：接受长度 + 交错的配对吞吐，扫 K=4,5,6,7
./bench_fair_fast.sh gsm8k 1      # T=1 无损采样：冻结 Gumbel + honest-q 验证
python benchmark_compile_all.py --drafter-only …   # 裸草稿器基线（K=0 种子）
```

vLLM 侧的复现（自搭 fork）用 `vllm_xpress/setup_vllm.sh` 一键装，装完 `verify_install.py` 自检；跑数用 `bench_vllm_accept.py --dataset gsm8k --no-spec`（AR 分母）与 `--method dspark`（Markov 基线）。

### 3.4 关键开关与坑位

| 项 | 作用与建议 |
|---|---|
| `xpress_topc` | 每轮只读写的 top-C 词表候选，默认 512（C=512 时与全词表在七基准上只差 bf16 噪声）；`0` 关闭、走全词表。上游的 vLLM 配置有此字段，且优先于 checkpoint config |
| `xpress_num_passes` | 推理时迭代轮数 K，存在 config.json 里；评测前先确认它是不是发布默认值 6；K 在 speculator 初始化时读取，改 K 要重开进程 |
| `method` | 仍是 `dflash`：写成别的会报方法名不存在；漏掉整个 `speculative_config` 则退化成普通自回归服务，没有投机 |
| T=1 | 走 lossless 采样（Gumbel 噪声每块抽一次、各轮共用；最后一代分布交验证器拒绝采样），K≥1 都成立，别自己改成逐轮重抽噪声 |

自训路径也有：vLLM 的 speculators 库已内置该算法（2026-10-05 合并），在线对着活体验证器训、直接写出 `vllm serve` 能读的 checkpoint；Qwen3-8B 的脚本在仓库里。

---

## 4. 数据对比

### 4.1 口径

- **单请求（Table 1）**：Qwen3-8B（非思考）+ dFlash block-16 草稿器，单序列、最多生成 2048 token；T=0 与 T=1（T=1 的 τ 取 5 个种子均值）；七个基准分三类——数学 GSM8K、MATH-500、AIME25；代码 HumanEval、MBPP、LiveCodeBench；对话 MT-Bench。基线 = 裸 dFlash、DSpark 的 Markov head（同数据、同配方、同步数预算、同损失表，只差纠正头结构）。
- **服务端（Table 2）**：vLLM speculative-decoding 栈、Qwen3-8B、贪心；v1 是 bs=16/32 两档、1024 token、注明 FlashAttention-3 后端，v2 扩成 bs=4/8/16/32、2048 token（EOS 截断）、MT-Bench 按全部轮次评；τ 跨 batch 变化从 v1 的 <1% 变成 v2 的 ≤4%，报均值。**两版数字有出入，引用时注明版本**：如 GSM8K 的 τ，v1 为 10.13、v2 为 9.82；bs=16 的 XPress 吞吐 v1 为 12,049、v2 为 11,795 tok/s（v2 另新增 bs=4/8 两档、XPress 在 bs=32 达 13,686 tok/s）。
- **延迟（Table 3）**：每块精修 µs，H200/SDPA、块 16；吞吐取 5 次均值（共享集群时钟会漂几个百分点）；单请求用 CUDA graph + 全模块 torch.compile。

![XPress 数据对比：τ、精修延迟、vLLM 大 batch](images/fig3-xpress-results.png)

> 图 3 · ① 七基准 τ（T=0）：dFlash 平均 6.25、Markov head 7.64、XPress 8.02，逐个基准 XPress 都最高，对 dFlash 提升 +18%（AIME25、LiveCodeBench）到 +56%（GSM8K）；② 每块精修延迟：K=1…8 为 150→681 µs，每加一轮 +75 µs，Markov head 固定 601 µs（15 步串行）；③ vLLM bs=16/32 的相对 AR 加速比与绝对 tok/s。数字取自论文 Table 1/2/3。

图 3 有三个看点。**第一，τ 在每个基准都赢，且 T=1 的差距更大**：T=0 均值 8.02 对 dFlash 6.25（+29%）；T=1 时 dFlash 掉到 4.94，XPress 保持 6.97，对 dFlash 的吞吐增益从 1.29× 升到 1.46×（最高 1.60×）——逐位边际离路径条件越远，早拒越多，补因果越值钱。MT-Bench 是扩散起草最难的一档（绝对 τ 最低），XPress 仍对 dFlash 拿到 1.36×（T=0）/1.39×（T=1），说明它修的正是草稿器最弱的地方。**第二，跟 Markov 头的差距（+5%）远小于对 dFlash 的差距（+29%）**：两者都补了因果，XPress 赢在「看到整块与隐状态」+「不串行」——按 K=4 算，精修 379 µs 比 601 µs 快 1.6×，而端到端只领先约 5%，因为每步的大头仍是目标的验证前向；项目博客也指出，这个延迟优势要在更大的块或更便宜的目标上才会完整兑现。**第三，大 batch 下绝对吞吐仍最高，相对 dFlash 的优势几乎与 batch 无关**（1.16–1.47×）：加速比对 AR 的比值被压缩（AR 自己随 batch 涨），但 XPress 的 τ 更高 ⇒ 每次验证摊掉更多目标前向，这个理由不随 batch 改变。

---

## 5. 总结和启示

### 5.1 三句话

1. **病根**：块扩散草稿器逐位从边际采样、目标按路径条件验收，两层分布对不上 ⇒ 块内第一个错位定上限，τ 上不去（T=1 更明显）。
2. **动作**：草稿器原样不动，加一个 r=256 的因果精修器（Fuse 三路 → Mix 严格下三角 → SwiGLU → Read 出偏置，加回 base logits），块内依赖用 K 轮 Jacobi 并行迭代解到串行不动点；共训时交叉熵 + TV 两项都对着「接受率」写，再加草稿锚与一致性两项。
3. **结果**：Qwen3-8B + dFlash 块 16，七基准 τ 6.25 → 8.02（+29%，最高 +56%），单请求吞吐均值 6.2×、T=1 对 dFlash 1.46×；K=4 的精修（379 µs）已快过 15 步串行（601 µs）且 τ 不输。

### 5.2 三条可迁移的启示

**修分布，不加候选、不改验证。** 同期的两条路都把问题当成「召回不足」或「顺序缺失」：树方法加候选、串行头加顺序。XPress 的出发点是「候选已经够了，缺的是在候选里挑对的因果信息」，于是只在 logits 上做加性纠偏——不加树、不改验证规则、无损由验证保证。对任何「一次出多个互相依赖的输出」的模型，这个思路都能用。

**把串行依赖交给不动点迭代，但要有收敛保证。** Jacobi 迭代在语言模型上单独用常常不收敛得快（CLLM 那类工作要专门训）；XPress 能「K≈6 就够」有三个前提：h、g 跨轮固定、混合器严格因果、种子（草稿的 argmax）已经接近。Prop. 2 给的是最坏界（B 轮），实际快得多；训练里的 consistency 项是让精修器习惯「自条件」的输入，而不是只在 teacher-forcing 下好。

**损失要对齐真正的计分规则。** 接受率 = 1 − TV 这个恒等式把「模型该往哪学」和「验证器怎么打分」接上了：ℓ1 到目标的距离不是正则，而是直接最大化接受率。再加上 `w_k` 对靠前位置的指数加权——因为前缀验收下一个位置的失败会废掉后面全部——这两个细节比换损失函数的名字更重要。
