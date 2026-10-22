# E5 步骤指令跟随：检测（阶段 1）、best-of-N 与 oracle 上限（阶段 2）、训练（阶段 3 草案）

2026-10-22。服务器 A100-2，工作目录（下文简称 E）：
`/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/`

## 0. 背景与目标

- checkQ_5k（方案 A，变体 `check_qlora`）：动作专家里只作用于 4 个检查 token 的 LoRA，策略与 B0 逐位相同。
  held-out（E0 官方测试场景的专家回放）上 cf_all 0.972、other 0.995、done 0.992 → 能分辨"指令与动作是否一致"。
- 但 held-out 只测了**专家**轨迹。E0（`eval/results/e0_b0_dev8/report.txt`）显示 B0 基本不听细粒度指令：
  反事实指令下 arm_follow 0.081（n=689），object_follow 0.596（n=438），且 90% 左右仍完成 demo 那一步。
  原因之一：RoboTwin 专家按物体位置决定用哪只手（如 `envs/blocks_ranking_size.py: pick_and_place_block`，`x<0` 用左手），训练数据里从来没有"换手"。
- 本文要回答：
  1. 检查器在**策略自己的动作**上能否发现"没按指令做"（阶段 1）；
  2. 只靠推理时 best-of-N 能把跟随率拉多高，及其 oracle 上限（阶段 2）；
  3. 阶段 3（训练让策略可被细粒度控制）的数据与实现方案（草案，开训前与 yandong 讨论）。

## 1. 规则（必须遵守）

- 只读：B0 对照 run `v2/runs/20261019_pi05_control_confirmation/`（含 B0 30K ckpt、官方 eval）、pinned upstream / RoboTwin（`benchmarks/RoboTwin2`）。只在 E 里写。
- 已有结果目录（`eval/results/*`）不要改；新实验用新 `--name`。
- 正在跑的 arm 用到的文件（`eval/eae_serve.py`、`eval/eae_run.py`、`eval/step_eval.py`）只能做**向后兼容的增量修改**（新 op / 新可选 spec 字段，默认行为不变），否则断点续跑会出错。
- GPU：不要在有活跃仿真的 GPU 上跑大 JAX 测试（2026-10-21 在 GPU 4 上跑测试把显存占满，导致 E1 仿真 OOM 崩溃）。先 `nvidia-smi` 看。不要把 FSDP 训练和 eval server 放同一张卡。
- 端口：`eae_launch.py` 的 server 端口 = `--port-base + gpu`；默认 59300，E1 用过 59600/59700/59800。新 arm 用 60000、60100 等未占用的段。
- 杀进程用 PID，不要 `pkill -f`。长任务 `setsid nohup ... < /dev/null &`。
- Python：仿真 `/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python`；JAX `/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python`；系统 python3 没有 numpy。

## 2. 相关代码（都在 E 下）

| 文件 | 作用 |
|---|---|
| `eval/step_eval.py` | E0 worker：每个场景先专家规划（缓存 `expert.pkl`），对每个步骤 k、每个指令条件（task/step/arm/object/motion）重建场景、回放专家到步骤 k 起点，然后策略在该指令下 rollout，预算 `max(budget_min, 2×步骤帧数+20)` 个动作。保存 `step{k}_{cond}.npz`（first_chunk、ee、closed、objects、ok）与 `rows.json`/`result.json`。 |
| `eval/step_e0_report.py` | E0 报告：`follow(row, data, objects)` 给出 arm_follow / object_follow 判定（阶段 1、2 的标签直接复用）。 |
| `eval/eae_launch.py` | 启动一个 arm：每张卡一个 policy server（`eae_serve.py`），每卡 `--sims-per-gpu` 个仿真 worker；可续跑；`--arm step` 用 `step_eval.py`。 |
| `eval/eae_serve.py` | policy server。`op=infer`：单个动作块；`op=check`：noise (n,50,32) → 共享前缀生成 n 个动作块 + `check` (n,3) = [指令分数(原始 logit), progress(sigmoid), done(sigmoid)]，分数是在请求的 `lang` 下算的。 |
| `eval/eae_run.py` | `noise()` 官方噪声；`select(rule, candidates, check, entropy)`：score / medoid / random / first。 |
| `eval/ck_heldout_eval.py` | 给**指定的**绝对关节动作块打分的参考实现（第 134–141 行：`policy._input_transform(dict(raw_observation(...), actions=chunk))['actions']` 转到模型空间，再 `model.check_chunks(obs, actions)`）。 |
| `code/pi05/src/openpi/models/pi0.py` | `sample_and_check`、`check_chunks`、`_query_outputs`、`_ck_predict`。 |
| `eval/step_captions.py`, `eval/step_annotate.py` | 步骤切分、caption 与反事实 caption（`Episode.steps()`、`counterfactuals`）；专家回放（`replay_planner`、`instrument(stop_at=k)`）。 |
| `checkpoints/pi05_aloha_full_base/checkQ_5k/5000` | 方案 A 检查点，`--variant check_qlora`。 |

## 3. 阶段 1 + 2：实现清单

总 GPU 时间估算：E0 实测 3307 次 rollout，平均 22 s（回放 4.4 s + rollout 14.8 s，平均 3 次调用）；16 个仿真并行约 1.3 h。
下面 T2 两个 arm 只跑 arm/object 条件，各约 0.5 h；T3 oracle 约 1.5 h。总计约 3 h 墙钟。

### T1 `eae_serve.py` 新增 `op=score`（增量，不改已有 op）

- 输入：`image, state, lang, actions`（(n,50,14) 绝对关节动作）。
- 做法：对每个块 `policy._input_transform(dict(raw_observation(image, state, lang), actions=a))['actions']` 得到模型空间动作，
  `observation` 用 `self._observation(image, state, lang)`，jit 后的 `model.check_chunks(observation, actions[None])`（参照 `ck_heldout_eval.py`）。
- 输出：`check` (n,3)，与 `op=check` 同格式（分数原始值，progress/done 过 sigmoid）。
- 用途：同一批候选在**另一条指令**下的分数（例如反事实条件下生成的块，在真实步骤 caption 下打分）。
- 验收：拿 `eval/results/ck_heldout/eval_checkQ_5k_e0.rows.jsonl` 里几条样本（场景数据在 `eval/results/ck_heldout/e0/<task>/episodeNNN.npz`，`shot_frames`/`head`/`left`/`right`/`qpos`），用 `op=score` 打真实块，与 rows 里的 `true` 一致（bf16，误差约 1e-2 以内）。

### T2 `step_eval.py` 支持 best-of-N（增量）

- 新可选 spec 字段 `candidates`（默认 None = 现有行为，`op=infer`）和 `select`（score/random/first）。`eae_launch.py` 里 `--candidates/--select` 目前只对 `--arm bon` 写进 spec，需要让 `--arm step` 也写进去（只在非默认时写，保证旧 spec 续跑一致，见第 127 行注释）。
- 每次调用：noise = `step_noise(seed, episode, k, call)` 作候选 0（与 E0 相同），候选 r>0 用 `SeedSequence([43, seed, episode, k, call, r])`；请求 `op='check'`；`eae_run.select(spec['select'], cands[:, :execute], check, [seed, episode, k, call])` 选一个执行。
- 额外记录到 `step{k}_{cond}.npz`：每次调用的全部候选 `cands` (calls,N,50,14)、`check` (calls,N,3)、`chosen` (calls,)；以及用 T1 在**真实步骤 caption** 下给全部候选打的分 `check_true` (calls,N,3)。
- 专家计划：cuRobo 规划不确定，为了和 `e0_b0_dev8` 逐场景配对，启动前把 `eval/results/e0_b0_dev8/<task>/episodeNNN/expert.pkl` 复制到新结果目录同位置（`step_eval.py` 第 122–124 行会直接读缓存）。目前只有 129 个场景有 pkl（bbh 全缺、blocks_ranking_size 缺 11 个），缺的会重新规划，报告时分开统计或只用这 129 个。
- 跑两个 arm（server 都是 checkQ，保证同一批候选）：
  ```
  JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
  CK=$PWD/../checkpoints/pi05_aloha_full_base/checkQ_5k/5000
  $JAX -u eae_launch.py --name e5_first_n8 --checkpoint $CK --variant check_qlora --arm step --conditions step,arm,object \
    --candidates 8 --select first --execute 25 --tasks @dev_8.txt --episodes 0-19 --gpus 0-3 --sims-per-gpu 4 --port-base 60000 --max-retries 30
  $JAX -u eae_launch.py --name e5_score_n8 ... --select score ... --gpus 4-7 --port-base 60100 --max-retries 30
  ```
  `step` 条件保留：既是参照，也给阶段 1 的 progress/done 校准提供数据。
- 验收：`e5_first_n8` 的 arm_follow / object_follow 应与 E0（0.081 / 0.596）在噪声内一致（`op=check` 与 `op=infer` 的数值差约 5e-3，见 `tests/t_bon_equiv_results_checkQ_5k.json` 的 P2/P3）。

### T3 oracle 上限：新脚本 `eval/step_oracle.py`（仿真 worker，可仿照 `step_eval.py` 结构，由 `eae_launch.py --arm step` 用 `spec['worker']` 指定，或单独写启动器）

- 子集：每任务 10 个场景（episode 0–9）× 每场景至多 3 个步骤 × {arm, object} 条件，约 400 个条件。
- 每个条件：
  1. 回放专家到步骤 k 起点（复制 `step_eval.py` 第 157–168 行），取 obs；
  2. `op='check'` 用该条件的指令生成 N=16 个候选（noise 同 T2），记下分数；再 `op='score'` 记下真实 caption 下的分数；
  3. 对每个候选 i：重建 + 回放到步骤 k 起点，**开环**执行该候选的全部 50 个动作，按 `step_eval.py` 第 187–193 行记录 ee/closed/objects 轨迹，用 `step_e0_report.follow(row, data, objects)` 判定是否照做（row 需要 `frames` 和 `instruction_frames`），同时用 `step_eval.step_success` 判定是否做了 demo 那一步。
- 每个候选约 12 s（回放 4.4 s + 50 个动作），16 个候选约 200 s/条件，400 条件 × 200 s ≈ 22 仿真小时 ≈ 16 并行 1.4 h。
- 输出每条件一个 json：每个候选的 follow、demo_step、score_inst、score_true。
- 注意：开环 50 步只看第一个动作块，对"抓取/放置"不完整，但手臂是否移动（>5 cm）与接近了哪个物体已能判定，正好对应 arm_follow / object_follow 的定义。

### T4 报告脚本 `eval/step_bon_report.py`

- 阶段 1（检测，用 `e5_first_n8`，执行的就是候选 0 = B0 行为）：
  - 每个反事实 rollout 的标签 = `follow()`；分数 = 第一次调用被执行块的 `check[0]`（指令下）及 `check[0] − check_true[0]`（反事实指令 vs 真实 caption 的差）。报告两种分数对 follow 的 AUROC（arm、object 分开），带场景 bootstrap 95% CI。
  - can_follow 报告：rollout 内所有调用的最大分数，阈值扫描下的 precision/recall。
  - `step` 条件：progress 预测 vs 实际（`success_at` 前的进度），done 预测 vs 实际完成时刻。
- 阶段 2：
  - closed-loop：`e5_score_n8` vs `e5_first_n8` 的 arm_follow / object_follow / 仍做 demo 步骤的比例，逐 (场景, 步骤, 条件) 配对的胜/负数。
  - oracle（T3）：oracle@N = 16 个候选里至少一个 follow 的比例（同时给 N=1,4,8,16 的曲线，从 16 个里取前 N 个）；score 选出的那个是否 follow；随机选的期望 follow 率 = 候选 follow 均值；候选内按分数排序的 AUROC。
- 结论判据：
  - oracle@16 很低（例如 arm < 20%）→ B0 的分布里几乎没有"照做"的动作，推理时挑选/引导无效，必须走阶段 3 训练（预期 arm 是这种情况）。
  - oracle 明显高于 first、且 score 选择接近 oracle → best-of-N 本身就能提高跟随（object 可能如此），可以作为论文里的推理时结果。

## 4. 阶段 3 草案：训练让策略可被细粒度控制（开训前讨论）

目标：策略在步骤指令下照做（arm_follow、object_follow 大幅提升），同时 task 指令下的成功率不降；检查 token 继续提供分数/进度/完成。

数据来源：
1. **反事实专家示范**：用 RoboTwin 专家 primitive 执行反事实步骤，例如步骤 k 原本是 `grasp_actor(block, arm_tag='left')`，改成 `arm_tag='right'` 或换物体。
   - 位置：primitive 定义在 `benchmarks/RoboTwin2/envs/_base_task.py`（`move` 957 行、`grasp_actor` 1240、`place_actor` 1381、`move_by_displacement` 1423；只读，用子类或 monkeypatch，在 E 里写）；步骤的 (arm, obj, verb, target) 来自 `step_captions.Episode.steps()` 的 `frames`/`counterfactuals`。
   - 流程：回放专家到步骤 k 起点（同 T3）→ 用反事实 frames 调对应 primitive → `self.move(...)` 规划执行 → 记录图像/状态/动作（参照 `ck_heldout_data.py` 的 `_take_picture` 包装与 `collect_data` 帧约定：action[t] = state[t+1]）。
   - cuRobo 规划失败 = 该指令在此场景"做不到"，作为 `can_follow=false` 的标签（检查器/planner 都需要）。
   - 场景用自己的 seed 200000+ panel（`eval/build_panels.py`），不要用官方测试 seed 100000+。
2. **策略自举（rejection-sampling fine-tuning）**：阶段 2 中 follow 且分数高的候选/rollout 作为额外示范（object 类指令可能足够多，arm 类可能很少）。

训练：Stage B，在 B0 上对策略加 LoRA（或解冻动作专家），数据 = 原 clean50 任务数据（task 指令）+ 真实步骤 caption 数据（已有标注 `eval/step_annotations/clean50/`，`StepCheckDataset` 在 `code/pi05/src/openpi/training/data_loader.py:105`）+ 反事实示范；检查 token 损失继续训练。配置入口 `training/eae_config.py`（新 variant、新冻结过滤器，用 `tests/t_freeze_filter.py` 检查只训练了预期参数）。

评估：E0 设置（`--arm step`）测跟随率；E1 设置（dev8 × 20，exec25）测 task 成功率不降；再接 E3 agent loop（planner 下发步骤，检查器报告 can_follow/progress/done）。
