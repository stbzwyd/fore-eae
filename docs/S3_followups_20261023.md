# 阶段 3 后续实验：对照组、仿真可行性审计、换物体失败排查（2026-10-23）

所在目录：`v2/runs/20261020_eae/`（下文简称 E）。所有命令都在 E 下执行。B0 run、官方评测和 upstream 一律只读，不修改。

- SIM python：`/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python`
- JAX python：`/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python`

## 0. 更正：E0 本来就是留出场景

- 阶段 3 的反事实训练数据（`training/cf_demos/dev8_ep0_9`、`dev8_ep0_29`）来自训练面板 `eval/scene_panels/train_s200000`，种子是 **200000–200029**。
- E0 和 E1 用的是官方评测场景，种子是 **100000–100019**（见 `results/e0_*/<task>/episode*/result.json` 里的 `seed` 字段）。
- 因此 v1 和 v2 在 E0 上测的都是**训练中没见过的场景**。之前说 v1 的 ep0–9 "见过"、ep10–19 "没见过"，这是错的：两半都没见过，只是 episode 编号相同。
- 这也意味着用户提出的"v2 泛化测试，测 160 个场景"，已有的 E0 就是答案：v2 的 arm/feasible 为 0.888，object/feasible 为 0.567，测的是 160 个留出场景。
- 注意：本文第 2 节在官方场景上生成的 cf_expert 数据只能用于审计，**绝不能放进训练数据**，否则 E0 就不再是留出测试。

## 1. 对照组：确认提升来自反事实数据

**目的**：v1/v2 和 B0 之间有三处不同：(a) 多训练了 5K 步；(b) StepCheckDataset 会以 0.5 的概率把 prompt 换成真实步骤描述（只用原始演示）；(c) 混入 25% 的反事实专家演示。
对照组只去掉 (c)，其余完全一样。

**命令**（A100-3，2026-10-23 01:30Z 已启动）：
```
cd training
B0=/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params
setsid nohup env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $JAX -u eae_config.py --mode train --stage B \
  --variant check --exp-name s3B_ctrl_5k_g8 --steps 5000 --fsdp-devices 8 --override ck_counterfactual_prompt=false \
  --init-params $B0 --schedule warmup_steps=200 --schedule peak_lr=1e-5 --schedule decay_steps=5000 --schedule decay_lr=1e-6 \
  > ../logs/train_s3B_ctrl_5k_g8.log 2>&1 < /dev/null & disown
cd ../eval; setsid nohup bash queue_s3.sh s3B_ctrl_5k_g8 s3ctrl > /dev/null 2>&1 < /dev/null & disown
```
与 v2 相比，只少了 `--cf-demos cf_demos/dev8_ep0_29 --cf-fraction 0.25`。v2 的完整参数见 `launch_receipts/*s3B_ep0_29_5k_g8_train.json`。

**时间**：数据加载约 16 分钟，训练约 1.2 s/it，共约 1.8 小时。之后 `queue_s3.sh` 自动跑 E0（约 1.5 小时），再跑 E1（约 1.5 小时）。
日志：`logs/queue_s3_s3ctrl.log`。结果：`eval/results/e0_s3ctrl_dev8`、`eval/results/e1_s3ctrl_exec25_dev8`。

**分析**：
```
$SIM s3_e0_compare.py e0_b0_dev8 e0_s3ctrl_dev8 e0_s3v1_dev8 e0_s3v2_dev8
$SIM e1_compare.py e1_b0_exec25_dev1+e1_b0_exec25_dev2 e1_s3ctrl_exec25_dev8 e1_s3v1_exec25_dev8 e1_s3v2_exec25_dev8
```

**判读**：
- 如果对照组的 arm/feasible 仍在 0.05 左右，说明换手臂能力完全来自反事实数据，这是预期结果。
- 如果对照组也明显上升，说明光是步骤描述训练就有作用，需要重新表述贡献。
- E1：如果对照组约 103、v2 约 105，说明反事实数据不伤任务能力。
- step/hover：B0 是 0，如果对照组也升到 1，说明这一项来自步骤描述训练，与反事实数据无关。

## 2. 仿真可行性审计：换物体失败是不是 RoboTwin 自身的限制

**问题**：E0 的 object 条件会在每一步的所有换物体描述里随机挑一个（`step_eval.py` 第 101 行），**不检查这个指令在仿真里能不能做到**。
cf_expert 换物体时**保留原来的手臂**（只把 grasp_actor 的 actor 换掉）。RoboTwin 的专家是按物体的 x 坐标选手臂的，所以换成对侧的物体后，原来的手臂可能根本够不着，或者 cuRobo 找不到抓取位姿。
有些物体本身也不能单臂抓，例如 move_can_pot 的 "grasp the pot with the left arm"，在第 0 号场景里专家就是 plan_failed。
在训练面板上，专家只成功执行了约 64% 的换物体指令（ep0–9 为 97/146，ep10–29 为 186/295）。所以 E0 的 object 分母里很可能包含大量连专家都做不到的指令。

**做法**：在 E0 的 160 个官方场景上运行同一个专家（cf_expert.py），得到 E0 每条反事实指令的专家结果，然后按专家结果拆分策略的跟随率。

```
# 2a 把官方场景写成面板格式，并复制 E0 的专家缓存（保证步骤和描述与 E0 完全一致；E0 有 129 个缓存，bbh 没有，会重新规划）
$SIM make_official_panel.py --tasks @dev_8.txt --panel scene_panels/official_dev8 --seed-from results/e0_b0_dev8 --out results/s3_cf_official_dev8
# 2b 专家执行反事实指令（A100-2，16 个 worker 分布在 8 张卡上，--stride 25 只保存少量图像；2026-10-23 01:35Z 已启动，约 2.5 小时）
setsid nohup $SIM -u cf_expert.py --name s3_cf_official_dev8 --tasks @dev_8.txt --episodes 0-19 --panel scene_panels/official_dev8 \
  --stride 25 --gpus 0-7 --num-shards 16 > ../logs/s3_cf_official_dev8.log 2>&1 < /dev/null & disown
# 2c 进度：数一下已完成的场景数（160 个即完成）
ls results/s3_cf_official_dev8/*/episode*/result.json | wc -l
# 2d 审计
$SIM s3_object_audit.py e0_b0_dev8 e0_s3v1_dev8 e0_s3v2_dev8 [e0_s3ctrl_dev8] > results/s3_cf_official_dev8/object_audit.txt
```

**注意事项**：
- cf_expert 会 chdir 到 RoboTwin 目录，所以 `--panel` 和 `--name` 由脚本自己解析成绝对路径，不要改成相对路径传给 worker。
- 如果 worker 崩溃（Vulkan DeviceLost），直接用同样的命令重新启动即可：已有 `result.json` 的场景会跳过，`rows.json` 会续跑。
- bbh 没有 E0 缓存，需要重新规划，专家给出的步骤可能和 E0 不同。描述对不上的行会显示为 `no_cf_row`，不计入任何专家结果组。

**判读**（看 `object/grasp/<专家结果>` 这几行）：
- 如果在 `followed`（专家能做到的）子集上，v2 的跟随率明显高于全体的 0.49，而 `plan_failed` 子集上很低，说明**换物体的天花板主要是仿真和任务本身的限制**。论文里应该报告专家可行子集上的跟随率，并同时给出专家可行率。
- 如果在 `followed` 子集上也只有约 0.5，那就是策略本身的问题，转到第 3 节。

## 3. 换物体失败排查

`s3_object_audit.py` 的第二张表会按轨迹把 grasp 换物体的 rollout 分成五类：
- follow：更接近被指令的物体；
- ignored：仍完成了原来的演示步骤；
- stalled：被指令的手臂几乎没动（<5 cm）；
- reached：到过被指令物体 5 cm 以内，但更接近原物体；
- other：其他情况。

第三张表是各任务的专家结果分布。

**判读**：
- other 多：手臂动了，但既没去原物体也没到新物体，可能是够不着、去错了位置，或者中途停住。下一步看 `step*_object.npz` 的 ee 轨迹，并对照 `results/s3_cf_official_dev8` 里专家的图像（stride 25）。
- reached 多：去了新物体但没抓住，是抓取位姿的问题。
- 集中在某个任务（例如 blocks_ranking_size 里三个积木挨得很近、handover_block）：说明是该任务的几何问题。

## 4. 状态和结果

- [x] 对照组：训练 → E0（06:58Z 完成，160/160）→ E1（08:21Z 完成，160/160）。结果见 4.0。
- [x] 审计：cf_expert 已完成 160/160，没有跳过的场景，也没有报错（02:05Z）。输出文件都在 `results/s3_cf_official_dev8/` 下：
  - `object_audit.txt`：`s3_object_audit.py` 的结果；
  - `object_pertask.txt`：`s3_object_pertask.py` 的结果，即可行换物体指令按任务拆分；
  - `grasp_distance.txt`：`s3_grasp_distance.py` 的结果，即真实抓取距离的标定和换物体 rollout 的结束状态。
- [ ] 结论写入 `versions/v4.md`

### 4.0 对照组结果（2026-10-23，全量，如实记录）

E0 共 3307 个配对 rollout（`results/e0_s3ctrl_dev8/compare_b0_v1_v2.txt`）。E1 共 160 个配对回合（`results/e1_s3ctrl_exec25_dev8/compare.txt`）。

| 指标 | B0 | 对照组 ctrl | v1 | v2 | 结论 |
|---|---|---|---|---|---|
| arm/feasible 跟随（n=169） | 0.047 | 0.030 | 0.834 | 0.888 | 换手臂能力**完全来自反事实数据** |
| arm/grasp 跟随 | 0.054 | 0.034 | 0.812 | 0.872 | 同上 |
| object/feasible 跟随（n=240） | 0.375 | 0.358 | 0.537 | 0.567 | 换物体的提升也来自反事实数据 |
| object/grasp 跟随 | 0.300 | 0.294 | 0.461 | 0.494 | 同上 |
| object/infeasible 跟随（n=198） | 0.864 | 0.768 | 0.667 | 0.520 | 下降，含义待查，见下 |
| step/all | 0.922 | 0.958 | 0.977 | 0.959 | 提升主要来自步骤描述训练 |
| step/hover | 0.00 | 1.00 | 1.00 | 1.00 | 来自步骤描述训练 |
| step/place | 0.917 | 0.975 | 0.967 | 0.925 | 同上 |
| motion/all：**忽略**换动作指令的比例 | 0.924 | 0.884 | 0.791 | 0.790 | 越低越好，见下方更正 |
| motion/press（原步骤是 press，指令改成 raise） | 0.975 | 0.525 | 0.400 | 0.500 | 不再一味照原步骤按下去，来自步骤描述训练 |
| motion/raise（原步骤是 raise，指令改成 press） | 1.000 | 1.000 | 0.725 | 0.658 | 来自反事实数据 |
| motion/lift（原步骤是 lift，指令改成 lower） | 0.988 | 0.994 | 0.988 | 0.894 | |
| task/press（任务指令下完成按压步骤） | 0.975 | 0.825 | 0.825 | 0.925 | **这一项才是真正的退化**，n=40，见下方更正 |
| E1 成功数（满分 160） | 103 | 106 | 97 | 105 | 都在噪声（约 ±7）之内；相对 B0 的胜/负：ctrl 15/12，v1 15/21，v2 22/20 |

**判读**：
- 符合预期：换手臂、换物体的跟随能力只来自反事实数据；只训步骤描述（对照组）学不会，arm/feasible 甚至略降，从 0.047 到 0.030。
- 步骤结构的提升（hover、place）来自步骤描述训练，与反事实数据无关。
- **更正（2026-10-23 10:30Z）**：之前把 motion 行读成了"动作退化"，这是错的。
  - `s3_e0_compare.py` 在反事实条件下报告的 success，含义是"仍然完成了原来的步骤"，也就是**忽略了新指令**。
  - motion 条件下指令换成了另一个动作，例如原步骤是 press，指令改成 raise。所以 motion 行越低，说明越不再忽略指令。
  - 但 motion 条件目前**没有跟随判定**：低只说明没做原动作，不能说明做对了新动作。要补一个 motion 跟随判定，见主线文档第 8 节。
  - 真正的退化只有 task/press：在任务级指令下，按压步骤的完成率从 0.975 降到 ctrl/v1 的 0.825、v2 的 0.925。n=40，胜/负 1/7、0/6、0/2，来自步骤描述训练。
- **补充（2026-10-23 晚）**：motion 跟随判定已经补上（`eval/s3_motion_follow.py`，结果在 `results/e0_s3ctrl_dev8/motion_follow.txt`）。
  - 结论是换动作基本没有学会。raise→press 一类原先算出 v2 为 0.15，后来核实是阈值假象（下降只有 2.0–2.2 cm，专家要 4–5 cm），真实跟随为 0，见主线文档第 8 节的更正。
  - press→raise 的忽略率从 0.94 降到 0，但模型只是停着不动，没有抬臂。
  - 另外发现，E0 有 328/3307 条 rollout（click_* 的 press/raise、blocks_ranking_size 最后一步的 raise）在起始状态就已经满足"完成"判定，不管给什么指令都算成功，以后报告时要剔除。task/press 这一项也受影响：n=40 里 22 条是这种行，真正有信息的只有 click_alarmclock 的 18 条。
  - 详见主线文档第 8 节。
- object/infeasible 的跟随率随反事实数据增加而下降，从 0.864 降到 0.520。这一项的 follow 代理在不可行指令下的含义还没有核对清楚，暂不解读。
- E1：四个模型都在噪声之内，反事实数据和步骤描述训练都没有伤到任务成功率，但也没有提升。

### 4.1 审计结果（2026-10-23，如实记录）

**(1) 约 1/3 的 E0 换物体指令，连 RoboTwin 专家也做不到。**
- E0 的 grasp 换物体共 180 条，其中专家 followed 111 条、plan_failed 61 条、not_followed 8 条。
- handover_block 的 40 条全部 plan_failed。move_can_pot 的 20 条中，plan_failed 12 条、not_followed 8 条，例如"单手抓锅"。
- 也就是说，这两个任务的换物体指令在仿真里本来就无法执行，这是仿真和任务设计的限制。
- 在这些做不到的指令上，v2 有 41/61 条退回去执行原来的演示步骤，是合理的行为。B0 的 "follow" 有 0.41，那是指标的假阳性。

**(2) 在专家能做到的子集上，跟随率（原指标，比较"靠近距离的增益"）：**

| 子集 | B0 | v1 | v2 |
|---|---|---|---|
| object/grasp | 0.261 | 0.622 | 0.667 |
| arm/grasp | 0.079 | 0.865 | 0.888 |

**(3) 剩下的约 1/3 "失败"，大多是指标造成的假象。**
- 原指标比较的是"接近被指令物体的距离增益"和"接近原物体的距离增益"哪个大。当原物体就在去往新物体的路上时，这个比较会判错。
- E0 里的 ee 是 `get_arm_pose` 返回的手腕点，不是指尖。真实抓取时 ee 到物体的距离按物体不同在 0.12–0.24 m 之间（例如 pillbottle 约 0.24 m，积木约 0.136 m），所以审计脚本里"5 cm 以内"的 reached 判定本身不成立。
- 改用结束状态来判断，看专家能做到的单帧 grasp 换物体（`grasp_distance.txt`）：

| 任务 | 结束时离被指令物体更近（B0 → v2） | 在真实抓取距离内闭合夹爪（B0 → v2） |
|---|---|---|
| beat_block_hammer | 0.30 → 1.00 | 不适用（锤子和积木的抓取几何不同） |
| blocks_ranking_size | 0.29 → 0.88 | 0.00 → 0.58 |
| move_pillbottle_pad | 0.05 → 1.00 | 0.00 → 1.00 |
| move_stapler_pad | 0.05 → 1.00 | 0.00 → 0.95 |

- B0 在 75–100% 的情况下移动了原物体（也就是抓了原物体），v2 只有 0–5%。

**结论**：
- 换物体"只有 0.5"，主要由两部分组成：一是仿真做不到的指令（约 1/3），二是指标的假阴性。
- 在专家能做到的换物体指令上，v2 基本都去了被指令的物体并闭合了夹爪。
- 论文里换物体应该这样报告：先给专家可行率，再在专家可行子集上，同时给出原指标和结束状态指标。

**仍需注意**：
- blocks_ranking_size 在真实抓取距离内闭合的比例只有 0.58，三个积木挨得很近，抓取精度有待确认。
- 物体位移 >2 cm 的比例只有 0.15–0.21。更正：反事实 rollout 并不是只执行 25 个动作，而是用满整个预算 max(40, 2×专家步长+20)（`step_eval.py` 第 181 行）。
  位移小的原因是 RoboTwin 的 grasp 步骤到夹爪闭合就结束了，抬起属于下一个步骤（move_by_displacement）。所以在 grasp 指令下，物体不动是正常的。
  要确认抓牢，需要"grasp X 之后接 lift X"的两步链式测试，现有的 step_eval 不支持。

## 5. E1 噪声复测（replicate 1）

**目的**：E1 中 B0 103、v1 97、v2 105 的差距都在噪声范围内（之前测过，复测时每个任务约有 4/20 个回合结果翻转）。
在同一批官方场景上换一组采样噪声（`--replicate 1`）再跑一次，合并后每个臂 320 个回合，配对比较。

**脚本**：`eval/queue_e1r1.sh`。它等 A100-3 上对照组的 E1 结束后才启动：先并行跑 B0（GPU 0–3，variant base，与原 E1 一致）和 v2（GPU 4–7），再并行跑对照组和 v1。
每对约 3 小时。日志：`logs/queue_e1r1.log`；结果：`results/e1r1_{b0,s3v2,s3ctrl,s3v1}_exec25_dev8`。
```
cd eval; setsid nohup bash queue_e1r1.sh > /dev/null 2>&1 < /dev/null & disown     # 2026-10-23 03:00Z 已在 A100-3 上启动
# 分析：逗号分隔同一臂的不同复测（按位置配对），+ 仍表示把多个目录合并成同一个复测
$SIM e1_compare.py e1_b0_exec25_dev1+e1_b0_exec25_dev2,e1r1_b0_exec25_dev8 e1_s3ctrl_exec25_dev8,e1r1_s3ctrl_exec25_dev8 \
  e1_s3v1_exec25_dev8,e1r1_s3v1_exec25_dev8 e1_s3v2_exec25_dev8,e1r1_s3v2_exec25_dev8
```
**注意**：`e1_compare.py` 原来以 (task, episode) 作为键，直接用 `+` 合并两个复测时，rep1 会覆盖 rep0。
现在已改成 (task, 复测序号, episode)，复测之间用逗号分隔。改完后用旧命令回归，结果一致（103/97/105，胜负 15/21、22/20）。

**经过（如实记录）**：
- 02:52Z 先在 A100-2 上启动（当时 8 张卡都空闲）。
- 02:54Z 另一位用户（wenqian）在 A100-2 上启动了 8 卡训练（每卡 66 GB），和我们的策略服务挤在同一批卡上，会大幅拖慢对方的训练，双方都有 OOM 风险。所以我在 02:59Z 手动停掉了所有 e1r1 进程。
- 中断前的部分结果移到了 `results/_aborted_e1r1_*`，不使用。
- 改到 A100-3 上排队。脚本在每对启动前会检查 GPU 上有没有其他用户的进程，有就每 5 分钟重试一次。

**结果（2026-10-23，两组复测全部完成；`results/e1r1_s3v2_exec25_dev8/compare_pooled.txt`）**：

| 臂 | 成功数（满分 320） | 相对 B0 的胜/负 |
|---|---|---|
| B0 | 209 | — |
| 对照组 ctrl | 207 | 27/29 |
| v1 | 197 | 30/42 |
| v2 | 207 | 41/43 |

- 四个模型的任务成功率没有可分辨的差别。v1 低了 12 个回合（30/42），是唯一稍微偏离的，但也接近噪声。
- 同一个模型、同一批场景，两次采样之间翻转的回合很多（v2 对 B0 共 84 个回合结果不同，净差只有 2）。所以单次 160 回合的 E1 不足以分辨几个点的差距。
- 结论和 4.0 一致：反事实数据和步骤描述训练都没有伤到任务成功率，也没有提升。E1 作为约束是满足的。
