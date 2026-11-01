# SPEC：CRAFT 式步骤技能瓶颈臂（2026-10-31，Claude）

<!-- claude-spec-craft-20261031 -->

用户 10-31 批准：按论文闭环推进；可以改 openpi 的注意力掩码；新臂使用原 C/D 的 8 卡训练槽。
- C（E4 加保持项）、D（press 减半）**取消，不训练**。脚本、READY、CPU 合同原样保留。
- watchdog 里 C/D 的训练阶段标记为 CANCELLED_BY_USER_20261031，不能自动启动。

**GPU 放行门槛**：8 卡训练必须等 Claude 在 G4_PROGRESS 追加放行标记 `claude-craft-release-20261031` 后才能启动。原因有两个：
1. "周一 00:00Z 后 A100 不开新臂"这条还等用户确认；
2. Claude 要先看 CPU 合同结果。

实现、CPU 合同和单卡冒烟可以立即开始。

---

## 0. 论文闭环和本臂的位置（先读）

| 闭环环节 | 证据 / 要做的 |
|---|---|
| **问题**：VLA 不执行细粒度命令 | E0 面板。ctrl 换手 4/102；FM 剩余动作 31/116 |
| **原因**：动作没有绑定到命令上 | 换手/换物体的终点方向余弦 .997/.984，换动作 ≈0；push 数据只修 grasp→push（+25.6pp，其余 +0.9pp）；损失类方法只压制原动作、生成不出新动作（PCC "两者都没做" 32→97） |
| **方法**：本臂 | 动作头只看技能/状态 query（瓶颈）+ 技能对比 + 借参考演示当目标的反事实"改变/保持"项。文献：CRAFT 2610.00524 |
| **效果**：事先写死，见 §7 | 规划器闭环、错命令照做、整任务不掉、留出动作对的迁移 |

**和 CRAFT 的区别（必须写进论文和 RESULTS_LEDGER，不能夸大）**
- CRAFT 只测了"换对象"：动作顺序固定，只换实体。**换动作是我们的扩展，没有文献证据。**
- CRAFT 在测试集上挑 checkpoint 再报告。我们用 dev 选、test 报。

---

## 1. E0 剩余动作面板（A100 只读核实，H20 分母）

| 动作对 | 行数 | 任务 | FM | 训练数据里有没有可借的参考 |
|---|---:|---|---:|---|
| hover→grasp | 20 | click_bell | 20/20（天花板） | grasp the bell 没有；grasp 动词在 46 个任务里有 |
| press→raise | 18 | click_alarmclock | 1/18 | click_alarmclock 本任务有 raise（同标签，精确） |
| raise→press | 58 | blocks_ranking 38，handover 20 | 7/58 | 按方块/盒子从没出现过；press 只在 click_alarmclock/click_bell/press_stapler/turn_switch（200 帧）→ 只能按"手+动作"借 |
| release→close | 20 | handover_block | 3/20 | 拿着盒子闭合从没出现；close 在 place_can_basket/press_stapler/turn_switch → 按"手+动作"借。**本臂把它作为留出迁移测试，见 §3.4** |
| grasp→push（另一面板） | 174 | 6 任务 | 59/174 | push 只在 FM 的推反事实演示里（55 段） |

- 判定规则：`eval/s3_motion_follow.py` judge() 第 56-81 行。
- 面板脚本：`eval/six_panel_report_20261027_r2.py`。
- 两者都不改。

---

## 2. 架构（新文件，不改 pi0.py）

### 2.1 新文件 `training/loss_variants/craft_model_20261031.py`

照 `language_bridge_check_model_20261027.py` 的模式写：Pi0Config/Pi0 子类，加上 `add_craft_to_train_config(config, base_init)`。

```python
@dataclasses.dataclass(frozen=True)
class CraftPi0Config(pi0_config.Pi0Config):
    craft_skill_queries: int = 32
    craft_state_queries: int = 32
    craft_beta: float = 0.03      # L_skill
    craft_gamma: float = 1.0      # L_change + L_preserve（两项等权）
    craft_tau: float = 0.1
    craft_aux_samples: int = 16   # 每个全局 batch 里算附加损失的锚点数（batch 64）
    craft_fm_only: bool = False   # True = 只有瓶颈 + L_fm 的对照臂
    craft_heldout_pairs: tuple = ("release>close",)
```

**query 参数**
- 宽度用 VLM（PaliGemma 2B）宽度，不是动作专家宽度。
- 初始化 = 预训练 token embedding 表的均值 + N(0, 0.02)。
- 均值用 CPU 从 B0/30000 params 算一次，存成 `training/craft_20261031/query_init_mean.npy`。
- **坑**：不能用随机初始化后的 embedding 算均值。init-params 加载时这两个参数在 checkpoint 里不存在，要像 bridge 的 base_init 一样补上。

### 2.2 两次前缀前向，动作头只看 query 的 K/V

π0.5 的状态是离散化后写在 prompt 里的（`Task: {text}, State: {state};\nAction: `）。所以：
- **技能前缀** = 图像 + 完整 prompt（指令 + 状态）+ 32 个技能 query；
- **状态前缀** = 图像 + **空指令** prompt（`Task: , State: ...`，只有状态）+ 32 个状态 query。

这是我们对 CRAFT 的落地选择：CRAFT 写的是"状态 query 不看指令"，没说本体状态怎么处理。状态前缀里只有状态 token，没有指令 token。图像 token 在前缀里双向注意，所以状态必须单独走一次前向，不能在一次前向里只靠掩码实现。

```python
def _query_kv(self, obs, queries, *, text: bool):
    # 图像 token +（text=True: obs.tokenized_prompt；False: obs.craft_state_tokenized_prompt）+ queries
    # ar_mask: 前缀部分照原来全 False；queries 处 [True] + [False]*(n-1)
    #   → 前缀 token 看不到 queries；queries 看全部前缀和彼此
    ...
    attn = make_attn_mask(mask, ar); positions = jnp.cumsum(mask, axis=1) - 1
    _, kv = self.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
    n = queries.shape[0]
    return jax.tree.map(lambda x: x[:, :, -n:], kv), positions[:, -1] + 1   # kv 的第 2 维是序列

def _velocity(self, obs, skill_kv, state_kv, x_t, time, next_pos):
    kv = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=2), skill_kv, state_kv)
    suffix_tokens, suffix_mask, suffix_ar, adarms = self.embed_suffix(obs, x_t, time)
    b, s = suffix_tokens.shape[:2]; q = self.craft_nq
    full = jnp.concatenate([jnp.ones((b, s, q), bool), make_attn_mask(suffix_mask, suffix_ar)], axis=-1)
    positions = next_pos[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, out), _ = self.PaliGemma.llm([None, suffix_tokens], mask=full, positions=positions,
                                     kv_cache=kv, adarms_cond=[None, adarms])
    return self.action_out_proj(out[:, -self.action_horizon:])
```

- `next_pos` 一律取技能前缀的下一个位置，训练和推理必须是同一个函数。
- `sample_actions` 重写成：两次前缀 → 用拼好的 query kv 做 10 步 Euler（照 `_denoise` 写）。

### 2.3 损失（`compute_loss_and_metrics` 重写）

```python
fm: v = _velocity(obs, skill_kv, state_kv, x_t, t, pos);  fm_loss = mean((v-u)^2, -1)   # 全部 64 个样本
if craft_fm_only or obs.craft_valid is None: return fm_loss
idx = jnp.argsort(-obs.craft_valid)[:K]              # 静态 K，取有效锚点；FSDP 下 gather 没问题
a = tree.map(lambda x: x[idx], obs) ...;  sg = jax.lax.stop_gradient
sig = 1 + mean(actions_a**2, axis=(-1,-2))            # CRAFT 的归一化
score(v_, u_) = -mean((v_-u_)**2, axis=(-1,-2)) / sig

# L_skill：正样本 = 另一条演示的同标签片段 p（图像、状态、prompt 都是 p 的）
#          负样本 = 锚点自己的图像 + 换掉的步骤命令（motion / arm / object 各最多 1 条）
cands = [_query_kv(pos_obs, Qs, text=True)] + [_query_kv(a with prompt=neg_k, Qs, text=True) for k in 0..2]
s = stack([score(_velocity(a, c, sg(state_kv_a), x_a, t_a, pos_c), u_a) for c in cands])   # (4, K)
s = where(valid, s, -inf);  L_skill = -log_softmax(s / tau, axis=0)[0]   # 正样本无效或没有负样本的锚点不计

# L_cf：动作头参数这一项不更新；参考状态表示 stop-grad；梯度只回到技能通路（VLM + 技能 query）
gd, st = nnx.split(self); frozen = nnx.merge(gd, jax.tree.map(sg, st))
#  改变项：反事实命令 ℓ̃ 就是上面某一个负样本（复用那一次前向，cf_index 指定）
v_c = frozen._velocity(r_obs, cands[1 + cf_index], sg(_query_kv(r_obs, Qt, text=False)), x_r, t_r, pos)
L_change = masked_mean((v_c - u_r)^2, ref_tmask)       # 只算参考片段里仍在该步骤内的时间步
#  保持项：命令 = "<当前步骤命令>, then <本集里另一步的命令>"，当前技能不变 → 目标还是 u_a
v_p = frozen._velocity(a, _query_kv(a with prompt=pres, Qs, text=True), sg(state_kv_a), x_a, t_a, pos)
L_pres = masked_mean((v_p - u_a)^2, anchor_tmask)
aux_k = beta * L_skill + gamma * (L_change + L_pres)
loss = fm_loss + scatter(aux_k into length-64 vector at idx) * (64 / K)   # 保证 batch 均值等于锚点均值
```

- 参考 r 的噪声和 t 独立采样：`x_r = t_r*noise_r + (1-t_r)*a_r`，`u_r = noise_r - a_r`。
- 每步额外的 VLM 前向：正样本 1 + 负样本 3 + 保持项 1 + 参考状态 1 = 6 次 × K=16 个样本。
- 预计每步约 3.3 s，FM 是 1.2 s/it。

**metrics 必须记**：fm_loss、craft_skill_acc（正样本分数高于全部负样本）、craft_change、craft_pres，以及各类负样本、改变项匹配方式的有效率。

---

## 3. 数据（新 wrapper，不改 StepCheckDataset 现有行为）

新建 `training/loss_variants/craft_data_20261031.py`：`CraftDataset(StepCheckDataset)`，在父类输出上加 craft_* 字段。

### 3.1 技能标签

- 标签 = step 的 frames 元组 `[(arm, verb, obj), ...]`。
- obj 为 `"object"` 或 None 时改成 `f"{task}:object"`，不然跨任务会混。
- 来源 `eval/step_annotations/clean50/captions.json`。
- CF 演示段没有 frames 字段：按模板解析 caption（如 "push the block with the left arm"）得到标签。解析失败的段不进参考池，并计数报告。

### 3.2 锚点（craft_valid=1 的条件，全部满足）

- 帧在标注步骤内；
- 本样本的 prompt 是步骤命令（沿用 ck_step_prompt_prob=0.5 的抽样结果）；
- 找得到正样本 p：同标签、**不同 episode**，优先同任务，进度差 <0.2。

CF 演示段（cf_check）不做锚点，只进参考池。

### 3.3 负样本、反事实命令和参考 r

- **负样本**：该步骤的 counterfactuals 里 kind=motion / arm / object 各取 1 条 caption。没有的就标 invalid。
- **反事实命令 ℓ̃**：在有效的负样本 kind 里均匀抽 1 个，cf_index 指向它。
- **参考 r** 的匹配顺序：
  1. 精确标签（不同 episode 优先）；
  2. 只有 kind=motion 时，退到"手+动作"匹配（每个 frame 的 (arm, verb) 都一致）；
  3. 都没有 → ref_valid=0。
- 记录 ref_match：1 精确，2 手+动作，0 无。
- r 的帧取在它所在步骤的前 60%；ref_tmask[t] = (帧+t < 步骤 hi)。

### 3.4 留出迁移测试

`craft_heldout_pairs = ("release>close",)`：锚点真动作是 release、换动作命令是 close 的这一类，**既不当负样本，也不当 ℓ̃**。CPU 合同要证明它出现 0 次。

### 3.5 字段（全部定长，推理时为 None）

- craft_valid
- craft_state_tokenized_prompt(+mask)（空指令 + 本帧状态）
- craft_pos_{images, image_masks, tokenized_prompt(+mask)}
- craft_neg_tokenized_prompt[3, L](+mask)、craft_neg_valid[3]、craft_neg_kind[3]、craft_cf_index
- craft_ref_valid、craft_ref_match
- craft_ref_{images, image_masks, state_tokenized_prompt(+mask), actions[H, 32]}、craft_ref_tmask[H]
- craft_pres_tokenized_prompt(+mask)、craft_anchor_tmask[H]

### 3.6 坑

- p、r 要从**原始帧**取，走和锚点完全一样的 transforms：resize、Aloha 动作转换、delta、14 维归一化、补 18 维 0。
  - r 的动作是 r 自己的块，delta 相对 r 自己的状态，**不要**像 ck_other_actions 那样平移到锚点状态。
- 全局帧号 → 数据集 index 的映射，在 MixtureDataset（标准 + CF 演示）下会偏移，用 item["index"] 建表并逐条验证。
- 训练时 p、r 的图像也要做 train 增强：preprocess_observation 各自用独立 rng。
- `models/model.py` 的 Observation 只能做**向后兼容的可选字段添加**（照 ck_* 的做法：from_dict、preprocess 透传、inputs_spec）。CPU 合同要证明：plain/check/bridge 三种已有配置的 inputs_spec 和 fake_obs 的 pytree 结构完全不变。

---

## 4. 训练配方（两段式；同一个第一段同时服务于对照臂）

不改 train.py，所以权重 ramp 用两段代替。以下全部从 B0/30000 开始，**数据混合和 FM 完全一样**：
- `--cf-demos training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z --cf-fraction .25`；
- `ck_counterfactual_prompt=false`、`ck_pc_w=0`；
- batch 64，ema 0.99，steps_dir clean50，lowdim 同 FM。

| 阶段 | 名称 | 内容 | 步数 | 学习率 |
|---|---|---|---:|---|
| S1 | `craft_20261031_s1_fmonly_s42` | 瓶颈 + 只用 L_fm（`craft_fm_only=True`），让动作头适应只看 query | 1000 | warmup 200 → 2.5e-5 恒定 |
| S2 | `craft_20261031_full_s42` | 从 S1 开始，全部损失 | 9000 | warmup 200 → 2.5e-5 → cosine 到 1e-6 |
| 对照 | `craft_20261031_fmonly_s42` | 从 S1 开始，仍只用 L_fm | 9000 | 同 S2 |

- 2.5e-5 来自 CRAFT 附录；架构变了需要更多适应，所以比 FM 的 1e-5 高。
- S2 保存第 4000 步（总步数 5k）和第 9000 步（总步数 10k）两个 checkpoint，用 dev 选。
- 预计时长：S1 约 40 min（含 17 min 准备）；S2 约 8.5 h；对照约 3.5 h。
- 训练入口：新写 `training/craft_20261031/launch.py`，模式同 `bridge_position_launch.py`：patch 配置，再调用 `eae_config.main(FM argv + 新 exp-name/init/schedule)`。写新 receipt。主机必须是 A100-3。
- 显存回退：8 卡 50 步试跑时如果 OOM，K 改为 8 并记录，**不要**改 batch 64。

---

## 5. 推理服务（不改 eae_serve/eae_launch/step_eval/eae_run）

- `eval/craft_serve_20261031.py`：照 `explore_e1_bridge_serve_20261027.py` 的写法，monkeypatch `eae_config.build_config`，套用 `add_craft_to_train_config(config, base_init=False)`。
  - 关键：`craft_fm_only` 等字段要从训练 receipt 读，或按 exp-name 固定映射。**不能**依赖 serve 端的 --override，因为 serve 不读 override。
- E0 和整任务：照 `eval/a100_eval_20261030/launch_r3.py` 的 Proxy，在 SERVERS 里新增 `craft`。
- 变体整任务：新建 r4 manifest/campaign，新增 service `craft` → craft_serve。r3 保持 SHA 锁不动。

---

## 6. CPU 合同（全部 PASS 才申请放行；结果写 `training/craft_20261031/CPU_ACCEPTANCE.json`）

用 dummy/小 gemma 配置：

1. **掩码 1**：技能前缀里，图像和文字 token 的输出与"不加 query"时逐位相同（max abs diff = 0）。
2. **掩码 2**：换 prompt 指令文字后，state_kv 不变（=0）；换状态，state_kv 变。
3. **瓶颈**：固定 skill_kv 和 state_kv 时，换图像或 prompt，v 不变（=0）。
4. **梯度**：
   - L_skill 对 craft_state 的梯度 = 0；
   - L_cf 对动作专家参数（llm 的 `_1` 分支、action_in_proj、action_out_proj、time_mlp_*）的梯度 = 0，对 craft_skill 的梯度 ≠ 0；
   - L_fm 对两组 query 的梯度都 ≠ 0。
5. **数据抽样 2000 条**，报告：
   - craft_valid 比例；
   - 各 kind 负样本的有效率；
   - 按动作对统计的 ref_match（精确 / 手+动作 / 无），必须列出 raise>press、press>raise、grasp>push、hover>grasp；
   - **release>close 出现 0 次**；
   - p 与锚点不同 episode：100%；
   - 所有帧来自训练数据（clean50 + CF 演示 split=train）。
6. **transforms**：ref_actions 形状 (50, 32)，后 18 维为 0；同一帧走 CraftDataset 和原管线，锚点字段逐位相同。
7. **向后兼容**：plain/check/bridge 的 inputs_spec 和 fake_obs 结构不变；用现有 FM checkpoint 起 plain 服务，做一次 CPU 推理，结果和改动前逐位相同。
8. **服务往返**：craft 配置在 CPU 上 sample_actions 能跑通、输出形状对、同 seed 结果确定。

然后做单卡冒烟（batch 8，20 步，loss 有限）。放行后再做 8 卡 50 步，记录 s/it 和显存。

---

## 7. 评测和事先写死的标准

**dev/test 划分**
- E0 场景按 scene id 奇偶划分：奇数 = dev，偶数 = test。
- 整任务：screen2 新场景 = dev，original160 = test。
- 选 checkpoint 和淘汰只看 dev；论文报 test，同时把全量数字也列出来。

**同机同批**
- CRAFT 的 E0 在 A100-3 上跑，入口、源码 SHA 和 FM42 A100 E0 固定源补测完全一致，按相同 scene key 配对。
- FM42 在 dev 场景上缺的行，在同一批里补跑。
- 每次都报六个面板 + 整任务 + 剩余动作的四个动作对分开计数（跟随 / 原动作 / 两者都没做）。
- test 阶段如果把部分评测放到 H20，FM（以及对照臂）要在同一台 H20、同一批次里重跑。不能拿 10-27 的旧 H20 FM 行做配对。

**淘汰线（S2 的 5k/10k 中，dev 更好的那个；只用 seed42）**
- **G1 主指标**：dev 剩余动作 CRAFT − FM ≥ +6 行；并且 press→raise、raise→press、release→close 三对里至少两对上升。
  - 不过 G1 → 停（结果照常入账）。
- G2：dev 原步骤下降 ≤ 5pp。
- G3：screen2 整任务下降 ≤ 10pp。
- G4：arm / object / grasp→push 在 dev 上任何一项下降都不超过 10pp。
- 过了 G1 但 G2–G4 有不过的：停在原地，报 Claude 决定，不自动淘汰。

**通过后**
- 训 `craft_20261031_full_s43`：S1、S2 都换 seed 43。
- 对照臂 s42 和 s43 都在 test 上评测。

**最终闭环标准（两个种子都满足，test 场景）**
1. 剩余动作 CRAFT > FM，场景 bootstrap 配对 CI 不含 0。
2. 留出的 release→close：CRAFT > FM（n=20，只描述，不作显著性声明）。
3. 错命令照做：arm / object / grasp→push 不低于 FM 3pp 以上。
4. 整任务 original160 和原步骤下降 ≤ 5pp。
5. 规划器闭环（变体整任务 r4，6 任务 × 20 场）：joint 列 CRAFT ≥ FM。
6. 归因：CRAFT 和瓶颈-only 对照比，剩余动作的差异要报出来。

另外必须说明：FM 是 5k 步、学习率 1e-5，本臂是 10k 步、2.5e-5，步数和学习率有混淆。所以对照臂才是归因依据。

---

## 8. GPU 安排和时间线（目标 11.15）

- **放行后**：A100 不再接纳新的评测项。正在跑的评测项等它自然结束（只按 PID 管理，不杀）。腾出 8 卡后先训 CRAFT。
  - 被推后的 A100 评测项（A 插值、FM42 rest480 等）放到 CRAFT 训练之后，或者转到 H20。登记保留，不删除。
  - 训练期间不要在 A100 上同时开评测服务（不和 FSDP 共处）。
- **时间线**：

| 时间 | 内容 |
|---|---|
| 11.1–11.2 | 实现 + CPU 合同 + 单卡冒烟 |
| 放行后 | S1 + S2 约 9 h，接着对照约 3.5 h |
| 约 11.4–11.5 | dev 评测（5k/10k 两个 checkpoint + 对照）→ 淘汰线 |
| 通过后 | s43 训练约 9 h；之后 11.6–11.12 跑 test 全量 E0、整任务和变体 r4，A100 + H20 并行 |
| 11.13–11.14 | 汇总、写入 RESULTS_LEDGER，留余量 |

- 所有结果，不论好坏，都追加写入 RESULTS_LEDGER。新名字，不覆盖，不对别人的运行用 --resume。

---

## 9. 坑汇总

1. 状态前缀必须带状态 token，不带指令文字。漏了状态的话，动作头就没有本体状态了。
2. `next_pos` 在训练、推理和 L_cf 里必须用同一种定义。
3. L_cf 用 split/merge + stop_gradient 冻结整个模型的副本。梯度只能从输入的技能 kv 回传，合同第 4 条要验证。
4. argsort 选锚点的 K 是静态的；有效锚点不足 K 个时，多出来的位置要按 valid 屏蔽掉，不能当真样本算。
5. serve 端不读 --override：新字段必须在 serve 包装里固定下来。
6. 不改 pi0.py、train.py、step_eval.py、eae_launch.py、eae_serve.py、eae_run.py。model.py 只允许加可选字段。
7. query 初始化均值必须来自 B0 的 embedding，并且要在加载 checkpoint 之后才有意义。
8. 共享目录里不能留 .pyc：`PYTHONDONTWRITEBYTECODE=1`，`python -B`。
9. 进程用 setsid nohup 启动，OMP_NUM_THREADS=8。启动前查清 8 卡上没有任何 compute PID。


## Claude 更正 2026-10-31 23:20（淘汰线改为两个噪声重复）

<!-- claude-craft-gate-correction-20261031 -->

A100 同批 E0 显示，同一模型两次噪声重复之间差别很大：
- press43 的剩余动作，rep0 是 40/118，rep1 是 30/118；
- fm43 是 32 和 29。

所以单次重复、dev 半数场景上"+6 行"的门槛落在噪声范围里。SPEC_CRAFT §7 的 G1 改成：
- dev 上 CRAFT 和 FM 都跑 rep0、rep1（同批、同场景、同噪声种子方案）；
- 两次重复的差值之和 ≥ +12 行，并且两次各自都 > 0；
- 三个难的动作对至少两对上升，按两次重复合计判断。

G2–G4 同样按两次重复的合计判断。原 §7 文本保留不改，以本更正为准。
