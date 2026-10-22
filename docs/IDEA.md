# 定稿：VLA 内部的步骤检查 token（Step Check Tokens）

> 运行目录：`v2/runs/20261020_eae/`（服务器 A100-2）· 定稿日期：2026-10-21 · 状态：Stage A 训练中，E0 诊断运行中

## 0. 一句话

**让 VLA 在执行规划器拆出来的每一步时，自己判断"我生成的这段动作是不是在执行这条指令、这一步做到哪了、做完没有"。** 这个判断有两个用途：在 VLA 内部用来从多个候选中挑出更好的动作；同时作为结构化反馈上报给上层规划器（VLM / GPT agent），由规划器决定下一步。

本文是后续 agent 闭环工作的前置论文。贡献类型是**架构 / 模块和 loss**，不是数据：动作数据不改，步骤标签全部从专家脚本自动生成。

---

## 1. 动机

后续的 agent 设想是：规划器拆解任务，逐步调用 VLA 执行，再根据反馈决定下一步。这要求 VLA 满足三点：

1. **能跟上细粒度的步骤指令。** 规划器下发的是"用左臂抓起锤子"这种步骤，而不是整条任务指令。
2. **能给出反馈。** 包括能否跟随、进度、是否完成、是否会失败。
3. **反馈能反过来改善 VLA 自身的表现**，而不只是一个外挂的监视器。

模块本身要通用，"simple but work"。

**痛点已有证据：**
- 文献：LIBERO-CF 测得 π0.5 只有约 13% 的时候会跟着反事实指令走；LangGap 等也有大量类似诊断。
- 我们自己的 E0 初步结果（第 6 节）：B0 基本不听步骤级的换手、换动作指令。

---

## 2. 方法

### 2.1 架构：action expert 里的只读检查 token

基座是 π0.5（openpi，JAX）：PaliGemma 编码前缀（图像 + 语言 + 状态），action expert 用 flow matching 生成 50×32 的动作 chunk，共 10 步去噪。

我们在 action expert 中、**干净（τ=0）的动作 chunk 之后**追加 `ck_queries=4` 个可学习的 query token：
- 它们能看到前缀 KV 和整个动作 chunk；
- 前缀和动作 token 都**看不到**它们（只读）。因此策略生成的动作与 B0 逐位相同（N=1 时）。
- 4 个 query 的输出做平均池化，再经线性层 `ck_out` 得到 3 个数：

| 输出 | 含义 | 损失 |
|---|---|---|
| `score` | 指令一致性：这个 chunk 是否在执行当前 prompt 的指令 | InfoNCE |
| `progress` | 当前帧在本步中的进度（sigmoid） | MSE（只用于 prompt 是步骤 caption 的样本） |
| `done` | 本步是否在执行窗口内结束（logit） | BCE（同上） |

代码：`code/pi05/src/openpi/models/pi0.py` 中的 `_ck_predict`、`_ck_loss`、`check_chunks` 和 `sample_and_check`；配置项见 `pi0_config.py` 的 `ck_*`。

### 2.2 训练目标

指令一致性用 InfoNCE：正样本是（真实 prompt，真实 chunk），与以下负样本竞争：

1. **动作负样本**：对真实 chunk 做扰动，包括 `freeze`、`stretch`、`gripper_hold`。复用已有 EAE 的负样本代码，每个样本都会用到。
2. **其他步骤的 chunk**：同一条 demo 中另一步的动作（时间上的反事实）。
3. **反事实指令**：同一个 chunk 配一条反事实步骤 caption，包括换手臂、换物体、换动作三类。实现上是第二次前缀前向，复用图像 embedding，只换语言 token。

总损失：`aux = 0.1·NCE + 0.1·progress + 0.1·done`，与原 flow matching 损失相加。

数据侧（`StepCheckDataset`）的规则：
- 有步骤标注的帧，以 0.5 的概率把 prompt 换成该步 caption，并附上进度、done 和一条反事实 caption；
- done 的定义是"本步在 25 个动作内结束"，与执行窗口一致。

### 2.3 自动生成的步骤标签（不需要人工标注）

- **`eval/step_annotate.py`**：重放 RoboTwin 官方训练 demo 存下的专家关节轨迹（`need_plan=False`），把每次任务级的 `move()` 记为一步，并记录构成它的原语，例如 `grasp_actor`、`move_by_displacement`、`place_actor`。
  - 重放时用 `ReplayPlanner` 替换 cuRobo 规划器。重放结果逐位相同，单次构建从 60–150 s 降到 0.4 s。
  - 帧号与 LeRobot 数据逐帧对齐。
- **`eval/step_captions.py`**：根据原语、手臂和场景物体生成步骤 caption 及三类反事实。
  - 例子："grasp the hammer with the left arm" 对应的反事实有 "...right arm"（换手）、"grasp the block..."（换物体）、"push the hammer..."（换动作）。
  - 物体名来自任务槽位或模型名；同类物体按左中右区分。
  - 训练用的 caption 会合并连续的相同步骤。
- **覆盖范围**：50 个任务 × 50 个 episode 全部标注完成，数据检查全部通过（D1–D4）。

### 2.4 训练阶段

| 阶段 | 训练什么 | 对策略的影响 | 状态 |
|---|---|---|---|
| **Stage A** | 冻结 B0，只训练检查 query 和 `ck_out` | 动作与 B0 逐位相同 | `checkA_5k` 训练中：5k 步，warmup 200，峰值 lr 3e-4，衰减到 3e-5 |
| **Stage B** | 在带步骤 caption 的 demo 上联合微调策略和检查 token，让策略学会跟步骤指令 | 策略改变 | **需要讨论后再启动** |

B0 是 π0.5 在 RoboTwin clean 50 任务 × 50 demo 上训练 30k 步的模型（`20261019_pi05_control_confirmation`，只读）。

---

## 3. 推理时的两种用途

### 3.1 VLA 内部提效：best-of-N 与中止重试

- 一次前缀前向得到 KV，**N 个候选噪声共享这份前缀 KV**，并行去噪得到 N 个 chunk。
- 检查 token 对 N 个候选一起打分，执行 `score` 最高的那个的前 `execute` 步（默认 25）。
- 若全部候选分数都低于阈值，就中止并重新采样。阈值按任务校准（与 E2 的 q90 阈值同一套流程）。**这部分尚未实现**，等 E2 校准完成后再加。
- 实现：服务端 `eval/eae_serve.py` 的 `check` 操作；客户端 `eval/eae_run.py` 的 `--arm bon`，已实现。
  - 选择规则有 `score`、`medoid`、`random`、`first` 四种；
  - 没有检查 token 的模型，check 输出为全零，因此同一套代码也能跑无打分的基线。

注意：N=1 只做监测时，动作与 B0 完全相同；做 best-of-N 后，实际执行的动作分布会改变。

### 3.2 给规划器的反馈

每执行完一个 chunk 上报：

```
{can_follow: score（校准后），progress: 0–1，done: bool}
```

规划器据此决定：
- 发下一步；
- 重试本步；
- 把本步拆得更细；
- 换个说法；
- 退回到更粗的指令。

**根据 VLA 的反馈来调整拆分粒度**，是查重时没找到先例的部分。上报接口和规划器都属于 E3，尚未实现。

---

## 4. 相关工作与差异

查重以摘要和检索片段为主，arXiv 正文未逐篇细读，结论需在写作前复核。

| 方向 | 已有工作 | 我们的差异 |
|---|---|---|
| 冻结 VLA 内部 verifier + best-of-N | DiVeR (2610.04933)、UF-OPS (2603.10282)、Hume、ForesightFlow、《What Frozen VLAs Already Know About Success》 | 它们打的是"会不会成功"；我们打的是"是否在执行**这条指令**"，用指令反事实训练，并且分数直接上报规划器 |
| 共享前缀 KV 给多候选打分 | TACO (2512.02834) | 共享 KV 只是实现手段，不作为贡献 |
| 预测未来特征来截断 chunk | PAV (2610.21434，π0.5 + RoboTwin 2.0)、VeriVLA | 我们的 EAE / MLP 前瞻残差结果作为对照和附录 |
| 进度 / done 上报规划器 | VLAs-as-Tools (2605.13119，π0.5 + RoboTwin)、Skill-VLA | 它们的进度不看动作；我们的输出以候选动作为条件，并带指令一致性 |
| 细粒度指令跟随 | FineVLA (2605.27284)、VPP2 (2610.10270) | FineVLA 的细粒度文本描述的是整个回合，不是逐步下发的指令；我们评测和训练的都是规划器式的步骤指令 |
| 语言条件增强 | CAG（π0.5 上的语言 CFG，+8.5%）、DeLock、LangForce | 它们的分数没被用于挑样本或反馈；CAG 作为 E1 的对照 |
| 扰动负样本 / 失败检测 | RoboMonkey、AHA、SAFECAST、SAFE、FIPER | 负样本思路相同，但我们加了指令反事实 |
| 失败后的规划调整 | Robo-COP（失败后退回脚本原语） | 我们调整的是指令粒度 |

**主张**：单个组件大多有人做过，但"用一个只读模块在 VLA 内部判断指令一致性、进度和 done，同时服务 VLA 内部的选择 / 中止和规划器的拆分决策"这一组合，以及从专家原语自动构建的 RoboTwin 步骤级评测，目前没有找到先例。

---

## 5. 实验设计

| ID | 问题 | 设置 | 对照 | 指标 |
|---|---|---|---|---|
| **E0 诊断** | π0.5 能否跟上步骤级指令？ | 在官方评测场景上重放专家轨迹到第 k 步开头，再分别用 5 种指令让策略执行本步：任务指令、真实步骤 caption、换手、换物体、换动作；同一 (场景, 步) 下各条件共享噪声 | B0；Stage B 之后的模型 | 步骤成功率；反事实跟随率（手臂 / 物体是否按反事实指令走）；首个 chunk 与真实 step chunk 的 L2；重放漂移 |
| **E1 提效** | best-of-N 是否提升步骤和任务成功率？ | dev8 × 20 episode，`execute=25`，N=4/8 | random、medoid、first（即 N=1）、CAG、DiVeR 式外挂 verifier | 任务成功率、步骤成功率、额外计算开销 |
| **E2 报告质量** | 分数能否预测"跟不上"和步骤失败？ | chunk 级标签 | MLP 前瞻残差的 log 臂（`logA_mlp`、`logA_agnmlp`，**保留作为基线**）、只看状态的探针（SAFE 式）、进度头（VLAs-as-Tools 式）、VLM 看图判断 | AUROC（按任务归一化）、校准（ECE）、提前量 |
| **E3 agent 闭环** | 反馈能否让规划器更好？ | 规划器在长程任务上拆步执行 | 固定粒度；规划器只看图片和错误日志 | 成功率、规划器调用次数、重试次数 |
| **E4 通用性** | 模块能否迁移？ | 第二个 VLA，或 RoboTwin 的其他 / 长程任务 | — | 同 E1 和 E2 |

dev8 指以下 8 个任务：`beat_block_hammer`、`blocks_ranking_size`、`click_alarmclock`、`click_bell`、`handover_block`、`move_can_pot`、`move_pillbottle_pad`、`move_stapler_pad`。

---

## 6. 目前的结果（截至 2026-10-21 06:00 UTC）

**基础设施**

| 项目 | 结果 |
|---|---|
| R1：ReplayPlanner | 和真实规划器的重放逐位相同（qpos 差 0.0），构建时间 60–150 s → 0.4 s |
| 步骤标注 | 50 个任务全部完成，数据检查 D1–D4 全部通过 |
| 4 个任务的部分 episode | 重放后 `success=False`，但轨迹误差约 3e-8、帧对齐，保留 |

**E0 部分结果**：只有 beat_block_hammer，19 个场景，每种条件 57 次步骤 rollout

| 给 B0 的指令 | 步骤成功率 | 跟随反事实 |
|---|---|---|
| 任务指令 | 1.00 | — |
| 真实步骤 caption | 1.00 | — |
| 换手臂 | 0.947（仍完成原步骤） | 0.053 |
| 换物体 | 0.789 | 0.579 |
| 换动作 | 1.00（忽略了指令） | 首个 chunk 与真实 step chunk 的 L2 只有 0.006 |

初步结论：B0 基本不听步骤级的手臂和动作指令，对物体指令有部分反应。这支持 E0 的动机，但需要等 8 个任务跑完再下结论。

**E2 基线：logA_mlp_dev8**
- 成功率 84/160 = 0.525。
- chunk 级失败的 AUROC 随提前量 k 变化：

  | k | 10 | 20 | 30 | 40 | 50 |
  |---|---|---|---|---|---|
  | AUROC | 0.41 | 0.53 | 0.65 | 0.74 | 0.75 |

**Stage A 检查 token（前 200 步）**
- ck_nce 1.51 → 1.09；
- ck_acc 0.26 → 0.50；
- ck_other_acc 0.53 → 0.76；
- done_acc 0.84；
- **cf_acc 约 0.50，仍是随机水平。**

**已有观察（旧 E1 第 2 批）**：执行步数越短，成功率越高。

| 每个 chunk 执行步数 | 成功率 |
|---|---|
| 10 | 74.4% |
| 25 | 64.4% |
| 50 | 54.4% |

因此 best-of-N 默认 `execute=25`，并需要和单纯缩短执行步数做对照。

---

## 7. 风险与开放问题

1. **cf_acc 停在随机水平。** 冻结的 B0 前缀可能本身就不编码步骤指令里的手臂和动作差别（与 E0 现象一致）。若 Stage A 结束时仍为 0.5，指令一致性就只能靠 Stage B 的联合微调，或者在 query 与语言 token 之间加更直接的交互。
2. **Stage B 必要性。** E0 显示 B0 不跟步骤指令，要让"规划器逐步下发"成立，很可能需要在步骤 caption 上微调策略。这一步会改变策略，**需要单独讨论后再开**。
3. **best-of-N 的收益上限。** 同一场景只换噪声，约 20% 的回合结果会翻转；oracle best-of-2 能多 +11pp。打分器要具备场景内区分能力才能吃到这部分收益，场景内 AUROC 需要单独报告。
4. **caption 质量的薄弱点：**
   - 第一个物块或碗的"next to"判断；
   - 叠放后碗的名称会漂移；
   - 悬空放置被描述为"桌子中间"；
   - a2b 任务的 caption 缺少方位；
   - 分不清是哪个瓶子、哪个面包；
   - turn_switch 被描述成 "press"；
   - `#` 占位键会破坏 step_eval 在 place_bread_basket 和 put_bottles_dustbin 上的接触检查。
5. **评测公平性。** 不改动 B0 控制组、官方评测和上游仓库（只读）；所有新结果只写在本运行目录。

---

## 8. 下一步

1. E0 跑完 dev8，出完整报告：`step_e0_report.py --name e0_b0_dev8`。
2. `logA_agnmlp` 跑完后做校准，和 `logA_mlp` 对比 E2 的 AUROC。
3. `checkA_5k` 训练完后先做离线 ck 评估（重点看 cf_acc），再跑 E1：bon N=4/8 × {score, first, medoid, random}。
4. 根据 E0 和 cf_acc 的结果，讨论是否以及如何开 Stage B。
5. 之后做 E2 的完整对照、E3 规划器闭环和 E4 迁移。
