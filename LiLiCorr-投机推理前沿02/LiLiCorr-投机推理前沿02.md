# 投机推理前沿 02｜LiLiCorr：同时打分，走通格点

> **不重写 token，只把 drafter 的 top-K 候选重排成一条连贯路径**

LiLiCorr 是给并行草稿器补「块内连贯性」的一道轻量打分头。DFlash 这类扩散式草稿器一次前向吐整块，但训练目标只是逐位置边际分布——每个 token 单独看都合理，拼成一句却不连贯；而前缀式验证只认最长正确前缀，断一处后面全废。LiLiCorr 不改验证、不重写 token：每槽保留 drafter 的 top-K 候选连成格点，两层 Transformer 对整格单次前向，为每个候选出 in / out 两个向量，相邻候选「搭不搭」就是前者 out 与后者 in 的余弦。904 个分值批量算完，串行链上只剩一次不碰权重的贪心 argmax。它与 drafter 联合训练，打分头约占每块延迟 3%，换来相对 vanilla DFlash 7%~19% 的接受长度、72 个设置里 63 个吞吐最高。

---

## 1. 解决什么痛点

### 1.1 两条硬约束

1. **验证是前缀式的**：目标模型并行验整块，但只接受从第 1 位起连续匹配的最长前缀——第 s 槽断了，s 之后写得再好也不计分。
2. **修连贯性必须够便宜**：吞吐 = 每轮推进的 token 数 ÷ 每轮耗时。若让块更连贯的代价是「每槽多跑一遍网络」，省下的时间会原样吐回去。所以打分只能并行算完，串行链上只许剩查表。

### 1.2 边际之病：每个 token 都合理，拼起来不通

自回归草稿（EAGLE-3 一类）的瓶颈是时间——多猜一个 token 多一步串行；并行草稿（DFlash 一类）一次吐整块，瓶颈是**训练目标只是逐位置边际**。它的逐槽交叉熵让各槽分布彼此不知道对方存在，推理各取 argmax 就出问题：上文是「The」时，槽 1 最高分是 `dog`、槽 2 是 `meows`，单个都合理，拼起来不通；中文「门口有一」也轻易拼出「一辆猫」。联合分布 `P(x₁…x_B)` 从未被任何训练目标建模，随块长指数增长、也造不出来。

### 1.3 后缀衰减：验证规则放大局部错误

位置越靠后接受率越低（suffix decay）。槽 1 选 `in` ✓、槽 2 选 `Los` ✓、槽 3 却给了 `York` ✗，目标模型验到槽 3 断开，槽 4–15 连被验证的机会都没有，本轮只推进 3 个 token。病根不是「每槽分布不准」，而是块内没有联合一致。

### 1.4 同期四条路线为何不够

| 路线 | 代表 | 做法与代价 |
|---|---|---|
| 逐槽串行纠正 | Domino、DSpark | 每槽跑条件头、吃已选 token；头 0.61 / 0.78 ms 每块 |
| 成对选择器 | DFlash2 | 骨干内局部卷积 + 相邻候选对打分；只看得到局部 |
| 显式联合建模 | 逐 token 串行草稿 | 条件于前一个 token；退回串行，放弃并行速度 |
| **候选格点重排** | **LiLiCorr** | 整格一次打分、相邻按 out→in 余弦相连、贪心走通 |

前三条都在答「下一个词是什么」，LiLiCorr 换了个问题：**drafter 已有的候选里，哪条路径自洽**。

### 1.5 问题收窄成一句话

怎样在不增加串行前向、不显式构造联合分布的前提下，给每槽已有的 top-K 候选联合打分，挑出最可能被整段接受的那条前缀？答案是「**打分候选，不重新预测 token**」：不重写 token 就不必改验证规则，输出分布逐位一致；候选池只有 120+1 个节点，天然塞得进融合算子与 CUDA Graph。

---

## 2. 原理介绍

按数据流走一遍共六步，核心八个字：**同时打分，走通格点**。

1. **候选格点**：块大小 B=16（槽 0 是 anchor，槽 1–15 是草稿槽），每槽留 K=8 个候选，共 120+1 个节点。
2. **节点向量**：四项等宽向量相加成 1024 维——目标模型冻结的 token 嵌入、该槽隐状态、5 个置信度标量过的小 MLP、槽位与排名两张可学习表。隐状态由同槽 8 个候选共享，彼此靠 token、置信度、排名三项区分，不必每个候选各背一份。
3. **两层 Transformer**：对 121 个节点做全自注意力，一次看遍整格；再与「产生最后一个已验 token 的目标隐状态」拼接一次——全 head 唯一一处拼接。
4. **out / in 余弦**：每个候选出两个单位向量，out 说「接下来能接什么」，in 说「需要什么前驱」，相邻候选分值就是二者余弦乘 σ=8。块内 14 个槽位对各算 K²、anchor 对算 K，共 **904** 个分值，15 次批量小矩阵乘算完。
5. **贪心遍历**：从左到右，每槽只在「上一已选候选」对应的那一行分值里取 argmax——不碰权重、不做矩阵乘，所以能折进 draft 的 CUDA Graph。
6. **共训练**：与 DFlash 骨干联合训练，监督只落在 oracle 前缀（覆盖与前缀性同时满足的连续槽位）上：交叉熵 + 干扰项惩罚（只罚目标模型也讨厌的候选），两项各按 0.25 与 DFlash 损失相加。

![LiLiCorr 原理总览：候选格点、节点构造、904 个相邻分值与贪心遍历](images/fig1-lilicorr-overview.png)

> 图 1 · LiLiCorr 原理总览：① 每槽保留 Top-K 连成格点，红虚线是逐位 argmax 的「dog → meows」——第 2 槽就断，绿线是 LiLiCorr 走通的「cat → meows → sweetly → every」；② 每个候选由四项等宽相加而成，再单次前向；③ 相邻候选按 out→in 余弦打分，904 个分值一次算完，串行链上只剩取 argmax；④ 关键成本与收益。

两点补充。一是为什么用余弦：不归一化时分值量级会失控，反过来把共享骨干练坏，σ=8 既给得出分辨率，又不会让 softmax 饱和。二是为什么不求真最优：用 DP 求全路径最优反而更差（9 个基准全降、平均 −2.6%），因为分值是按局部目标训出来的，只对「逐槽贪心」这套走法校准；把整条链相加，会让「早槽让一步、换条宽尾巴」显得划算，可前缀验收下那条尾巴永远走不到。

![LiLiCorr 细节：节点构造、相邻候选余弦打分与训练目标](images/fig2-lattice-scoring.png)

> 图 2 · 从左到右：A 节点怎么造——四项等宽相加后被 2 层 Transformer 看一遍，再与目标隐状态做唯一一次拼接；B 一对相邻候选怎么打分——前驱的 out 与后继的 in 做余弦，σ=8，对 K 个候选 softmax 后取 argmax 走一步；C 训练怎么教——oracle 前缀上的交叉熵 + 目标加权干扰项惩罚，与 DFlash 损失按 0.25 / 1.0 加权共训。

规模与开销：head **36.76M** 参数（Qwen3-8B）/ **32.04M**（4B）；实测 8B 每块 **0.299 ms**、占块延迟 **3.3%**（4B 0.276 ms / 4.5%）。

---

## 3. 服务部署

两条服务栈都能跑：**vLLM 侧**走 vllm-project/speculators（v0.10.0 起内置），**SGLang 侧**用 `--speculative-algorithm DFLASH` 加载声明了 `LiLiCorrDraftModel` 的 checkpoint。论文的评测栈是 SGLang、单张 H100、块大小 16、并发 1。

### 3.1 环境

- **vLLM / Speculators**：speculators v0.10.0+，LiLiCorr draft 需 **vLLM > v0.35.0**。
- **SGLang**：main 分支已支持，head 自动构建、加载并折进 draft CUDA Graph；支持本地 GGUF（NVFP4 权重 + 16-bit 激活）。

### 3.2 训练（Speculators）

默认 5 层草稿、块大小 8、CE 损失；**必须用完整的 verifier 词表**，anchor sampling 保持关闭（默认即关）。

```bash
speculators train \
  --speculator-type lilicorr \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --num-layers 5 \
  --lilicorr-w-ce 0.25 \
  --lilicorr-w-pen 0.25 \
  --loss-implementation fused \
  --scheduler-type cosine \
  --epochs 6
```

损失即论文的 base objective（DFlash 损失 + 0.25×CE + 0.25×干扰项惩罚），两个权重由 `--lilicorr-w-ce`、`--lilicorr-w-pen` 调；`--loss-implementation` 只有 `fused` / `eager`，**`fused_linear` 不支持**；head 几何写进 checkpoint 的 `dflash_config`。数据可离线（先出隐状态，`--hidden-states-path` 配 `--on-missing raise`）或在线（`--vllm-endpoint http://localhost:8000/v1 --on-missing generate`）。

### 3.3 vLLM 启动

```bash
vllm serve ./checkpoints/checkpoint_best --port 8000
```

要改块大小、或把 speculator 挂到另一个量化 verifier 上，用长格式：

```bash
vllm serve Qwen/Qwen3-8B \
  --speculative-config '{
    "method": "dflash",
    "model": "/path/to/lilicorr-checkpoint",
    "num_speculative_tokens": 15,
    "draft_sample_method": "probabilistic"
  }'
```

两个易错点：**方法名仍是 `dflash`**（LiLiCorr 是 dflash 家族的一种头）；**`num_speculative_tokens` = 块大小 − 1**。

### 3.4 SGLang 启动

LiLiCorr **不是独立的 `--speculative-algorithm`**，而是 checkpoint 的属性：用 `DFLASH`，靠 config 里的 `architectures: ["LiLiCorrDraftModel"]` 与 `lilicorr_*` 几何字段生效。

```bash
python3 -m sglang.launch_server \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB \
  --trust-remote-code \
  --tp-size 1 \
  --context-length 4096 \
  --max-running-requests 4 \
  --max-total-tokens 8192 \
  --max-mamba-cache-size 32 \
  --mem-fraction-static 0.6 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF \
  --speculative-dflash-block-size 8 \
  --speculative-draft-attention-backend triton
```

### 3.5 关键开关与坑位

| 项 | 作用与建议 |
|---|---|
| `architectures` | 必须 `LiLiCorrDraftModel`。写成 `DFlashDraftModel` 又带 head 权重，会**静默忽略 head**、接受长度悄悄掉一截；反过来声明了却权重不全，直接加载被拒 |
| attention 后端 | 须选 `needs_cpu_seq_lens=False` 的：`fa3`、`triton`、`trtllm_mha`、`trtllm_mla`、`flashmla`、`dsa`；`FlashInfer` 每步多一次 D2H 同步，会吃掉 16 槽位块的吞吐。该标志对 target 与 draft runner 取 OR，**两边都得退出** |
| `SGLANG_ENABLE_LILICORR_SAMPLING=1` | T>0 时每槽从 `softmax(scores/T)` 采样并公布 proposal，默认关；Qwen3-8B、T=1 约 **+6% 接受长度 / +6% 端到端**，每块开销 <1%；**只在 folded path 上开** |
| `conv_kernel_size` / `conv_group_size` | `dflash_config` 里，默认 0；非 0 即 LiLiCorr+conv。**丢了会静默退化成无卷积父模型**，接受长度降却看不出来 |
| 多卡 / 量化 | **不支持 CUDA DP attention**；NVFP4A16 head 走 Marlin，限 **TP=1**；块大小按场景重扫（官方示例 8，论文 16） |

上线先查四件事：`architectures` 与 `lilicorr_*` 是否对上（静默忽略 head 是其中最贵的错）；后端是否 fa3/triton 一类且目标侧也退出 `seq_lens_cpu`；T>0 时是否走 folded path 并开了采样开关；多卡 DP 是否换方案。验收只看 tokens/s 或每有效 token 耗时，别只看接受长度。

---

## 4. 数据对比

### 4.1 口径

9 个基准 × 2 个规模（Qwen3-8B / 4B）× 2 种解码（greedy、T=1）= **36 个设置**，加 SPEED-Bench 吞吐扫描（输入 1K/2K × 并发 1~32 × 三熵档）**36 个操作点**，共 72 个。所有系统同 SGLang 后端、同数据、同 6 epoch；Domino 用 512 anchors 的 widened 配置，DSpark 用 width-matched 块 15，DFlash2 由第三方同契约重训。τ 是块加权接受长度；同节点重复运行差异 ≤0.94%，1% 内记平手。

![LiLiCorr 数据对比：逐基准加速比、打分头成本、平均接受长度与吞吐](images/fig3-lilicorr-results.png)

> 图 3 · 数据对比（数字为论文 v2 主表）：① 9 个基准 × 2 个规模的 greedy 加速比，LiLiCorr 平均 4.53× / 4.36×、DFlash2 4.44× / 4.32×，只在 HumanEval 落后；② 打分头每块毫秒数与占块延迟——LiLiCorr 0.299 ms / 3.3%（8B）、0.276 ms / 4.5%（4B），DSpark 0.779 ms / 8.1% 为对照；③ 4 个设置的平均 τ 与吞吐，自回归基线 149 / 232 / 147 / 228 tokens/s。

图 3 有三个看点。第一，加速比是全文唯一一张「不是处处第一」的表：8B 只在 HumanEval 落后 2.2%，4B 落后四项，但除 HumanEval 外都在 1% 内。第二，相对 vanilla DFlash，greedy 的 τ 从 5.59 升到 6.44（+15.2%）、T=1 从 4.57 升到 5.46（+19.5%），吞吐在 72 个设置上全部更快，正文口径 **+6%~+14%**。第三，打分头顶多花 0.299 ms，约为 DSpark 的 1/2.6、Domino 的一半；反过来 DSpark 在 T=1 下 τ 高 3.1%，却因为头多花 0.48 ms、每秒少验 7.2% 的块，吞吐反而落后——τ 和耗时得记在同一本账上。

---

## 5. 总结和启示

### 5.1 三句话

1. **病根**是只学边际、不学联合：每槽各取 argmax，拼出「每步都合理、整句不通」的块，前缀验收把一处断裂放大成整块作废。
2. **动作**：每槽留 top-K 连成格点 → 两层 Transformer 看遍整格、与目标隐状态只拼一次 → 每候选出 out / in 向量 → 相邻按余弦打分（904 个批量算完）→ 贪心遍历取 argmax → oracle 前缀上用 CE + 干扰项惩罚共训练。
3. **结果**：36.76M 参数、约 3% 块延迟，换 7%~19% 接受长度、6%~14% 吞吐；72 设置 63 最高 / 6 平 / 3 落后，并发 36 点全胜，SPEED 44 个分类单元全胜、多语言领先最宽；验证规则一字未改，输出分布与目标模型一致。

### 5.2 三条可迁移的启示

**收紧接口，反而换来更稳的收益。** 只做「在候选池里重排」：不改验证、不重写 token、不重新对标输出分布——动作空间一变窄，lossless 就由结构保证。先问「能不能不改推理契约，只在已有的离散选择里做决定」。

**别显式造联合分布，把似然写成内积。** 块概率随块长指数爆炸，但相邻对的「搭不搭」可由 out / in 两组向量的内积给出——要结构、不要维度。

**训练目标要与验收规则同构。** 求全局最优反而更差、逐槽局部 softmax 才对、监督只落在 oracle 前缀、干扰项只罚「目标也讨厌」的候选——这四件事说的是同一句话：训练时优化的量，必须是部署时真正被计分的量（最长正确前缀）。


---

## 6. 附录：verl-SpeCo 接入新算法的六层扩展点

本节把 LiLiCorr 从「论文里的方法」落到「训练框架里能跑的代码」，对照 [verl-SpeCo PR #168](https://github.com/verl-project/verl-SpeCo/pull/168) 的 41 个文件改动，总结出一套**接入新算法需要碰哪些层、每层改哪个文件**的地图。

![verl-SpeCo 接入新算法的六层扩展点：模型层、训练后端、工厂注册、训练接线、配置示例、测试验证](images/fig4-verl-speco-extension-points.png)

> 图 4 · verl-SpeCo 接入新算法的六层扩展点。前两层（模型层、训练后端）为纯新增代码；中间三层（工厂注册、训练接线、配置示例）为既有代码的改动点；最后一层为测试验证。共 41 个文件：新增 19、改动 22。

### 6.1 六层各改什么

| 层 | 数量 | 关键文件 | 判定标准 |
|---|---|---|---|
| 1 模型层 | 新增 4 | `configuration_lilicorr.py`、`modeling_lilicorr.py`、两个 `__init__.py` | 能 import、config 往返一致 |
| 2 训练后端 | 新增 1 · 改 1 | `lilicorr_trainer_backend.py`（主体 504 行）、`dflash_trainer_backend.py`（`_block_lattice_loss` 钩子） | 基类钩子不影响其余 8 个算法 |
| 3 工厂注册 | 改 2 | `backends/factory.py`（SUPPORTED 元组 + 分支）、`models/auto.py`（架构白名单 + 别名分支） | 两条注册链都通 |
| 4 训练接线 | 改 16 | `base_trainer.py`（9 处）、`draft_training_loop.py`（7 处）、`vllm_runtime.py`（73 行）、`oldlogprob_layer_ids.py` 等 | 训练能跑、指标看得见、服务能起 |
| 5 配置示例 | 改 3 | `speco_base.yaml`（+21 键）、`docs/usage.md`、`examples/run_qwen3-8b_drafter_lilicorr_vllm_npu.sh` | 照着 example 能复现 |
| 6 测试验证 | 新增 14 | `test_lilicorr_*.py` ×9、`lilicorr_golden.json`、`tests/integration` ×3 | 单测不跳过、数值对 golden |

### 6.2 三个关键判断

**为什么新增的「块状格子损失」挂在 `_block_lattice_loss` 而不是既有的 `_auxiliary_loss`。** 后者看到的是 `[n_rows, H]`，块维度已经丢失，无法重建 `[bsz, nb, block, H]`；而格子损失需要 `block_keep_mask`、`anchor_positions`、`context_feature`、`document_ids` 这些只存在于 `forward()` 局部变量里的量。基类新增类属性 `_block_lattice_loss = None`，子类用**名字遮蔽**（name-shadowing）定义同名方法即激活——8 个既有算法零改动、零行为变化；若改成 `raise NotImplementedError` 的抽象方法，9 个子类都要补空实现。

**为什么 `model_type` 与 `architectures` 必须分离。** 导出的 checkpoint 里 `model_type` 必须是 target 家族（如 `qwen3`，供 transformers `AutoConfig` 解析），`architectures` 才写 `LiLiCorrDraftModel`（供 vLLM 分派）。写死 `qwen3` 会破坏非 Qwen target（P1-3）。

**为什么第 4 层要改 16 个文件。** 这套架构里算法身份没有单一注册表——`speculative_algorithm` / `model_type` 这个字符串在全仓库被 20 多个子系统各自独立匹配。其中只有 3 个位置漏改会报错（`vllm_runtime` 的 5 条校验、`sglang_runtime` 的显式拒绝、`standalone_tq_producer` 的 saved_hidden 拒绝）；其余 13 个漏改是**静默失效**——`standalone_layer_ids` 层号错位但形状合法、`standalone_tracking` 漏加则 wandb 上什么都看不到、`rollout_publish` 漏加则热发布缺 lm_head。

### 6.3 接入新算法的最小检查表

1. **能 import**：`from verl_speco.models.<algo> import XxxDraftModel` 成功，`XxxConfig().to_dict()` 往返一致；
2. **两条注册链都通**：`factory.SUPPORTED_DRAFTER_ALGORITHMS` + `models/auto.py` 白名单/别名分支；
3. **基类钩子不伤旧算法**：跑一遍 DFlash 单测确认零回归；
4. **指标看得见**：wandb 上能看到新算法的专有指标（这一条最容易被误判为「已接好」）；
5. **服务能起**：vLLM 能加载导出的 checkpoint，`num_speculative_tokens == block_size - 1`。
