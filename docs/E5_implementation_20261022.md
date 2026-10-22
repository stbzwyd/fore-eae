# E5 阶段 1、2 实现与运行

任务依据：[E5_step_following_spec.md](E5_step_following_spec.md)。只修改本 EAE run 内的评测代码；Stage 3 未实现训练、未开训。

## 已实现

| 任务 | 文件 | 行为 |
|---|---|---|
| T1 | `eval/eae_serve.py` | 新增 `op=score`，接受 `(N,50,14)` 绝对关节动作，逐块经过 policy 输入变换，再调用 JIT `check_chunks`。返回 instruction 原始分数、progress/done sigmoid。旧 op 不变。 |
| T2 | `eval/step_eval.py` | `candidates` 缺省时仍走 E0 infer。设置后 candidate 0 保留 E0 噪声，其余用 `[43,seed,episode,step,call,r]`。保存全部候选、两种 caption 分数、选择索引、每次调用起点和实际执行长度。 |
| 启动与配对 | `eval/eae_launch.py`, `eval/step_artifacts.py` | step arm 支持 candidates/select、expert-source、oracle worker。旧 spec 的默认字段集合保持一致。复制缓存前检查场景 panel；已有缓存只比对，不覆盖。生成 `expert_pairing.json`。 |
| T3 | `eval/step_oracle.py` | 默认前 3 步、arm/object。固定 N 个候选，分别重建并回放至同一步骤起点，开环执行 50 动作。逐候选保存轨迹和标签，支持候选级续跑。 |
| T4 | `eval/step_bon_report.py` | 检测 AUROC/场景 bootstrap、can_follow 阈值扫描、progress/done 校准、闭环配对胜负、oracle@1/4/8/16、score/random、候选内排序 AUROC。 |
| 自动流程 | `eval/e5_pipeline.py` | 等待无 GPU 进程的卡和空端口，运行真实分数验收、三组烟测、完整两组闭环、oracle、报告。失败即停。 |

新可选参数只有显式使用时进入 spec。活跃 E1 使用的 `eae_run.py`、模型实现和 checkpoint 均未为此任务改写。修改前的三个评测文件保存在 `implementation/e5_20261022/source_before/`；增量补丁为 `incremental_changes.patch`。

## 方法细节

- `expert.pkl` 哈希完全相同且语义指令相同，才进入配对胜负统计。E0 缺少缓存的 31 个场景重新规划，报告将 E0 配对与重新规划分层；不会把同一 seed 当作同一专家轨迹。
- first 和 score 共享候选噪声契约；选择不同后，闭环状态自然不同。不能把后续调用中的同编号候选视作相同动作。
- oracle 每个候选都重建环境；回放起点相对生成候选时的 EE/物体位置偏差超过 5 mm 时失败并允许重试，不将这种错误计作不跟随。
- RoboTwin 的 `eval_success` 会令之后的 `take_action` 直接返回。oracle 只在自己的环境实例中逐动作清除此标志，并确保动作上限至少覆盖 50 步，保证测量固定开环时域。普通 E0/闭环流程不做此改动。
- follow 判定直接调用 E0 `follow()`，沿用动作执行后采样的轨迹约定。oracle 保存 50 点，完成 demo 的标签取整段中是否曾满足 `step_success()`。
- progress 的实际标签是成功 rollout 的 `call_start / success_at`，这是时间代理量，不是几何进度；未成功 rollout 不伪造 progress 标签。done 对齐训练定义“未来 25 动作内首次成功”，不足观察窗口且未成功的调用作为右删失剔除。
- can_follow 主表使用“实际执行候选在各调用中的最大分数”；另给“任意候选最大分数”扫描，但后者的标签仍是实际执行 rollout 的 follow，不能当作候选可行性的真值。
- 候选内排序 AUROC 在每个条件内部算，再对可定义的条件取均值；单类候选集合单独报告剔除数。bootstrap 以完整 `(task,episode)` 为单位。
- oracle 是首块 50 动作的结果；闭环使用 exec25，两者时域不同。结论只针对当前采样器和评测定义，不证明所有推理引导方法都无效。

## 验证和状态

CPU 验证：最初的 9 项检查未覆盖 WebSocket 只读数组。修复后扩展为 10 项，最新日志在 `implementation/e5_20261022/validation/readonly_actions_regression/cpu_tests_final.log`。覆盖只读/可写输入在真实原地变换下均不修改调用方动作、历史布局超过 5 个候选时的分块、候选噪声、请求 caption、旧 spec、缓存保护、AUROC/tie/单类、配对排除、校准删失、oracle 重建及续跑。

真实 GPU 验证由后台队列执行，不能用 CPU 测试替代：

1. `tests/t_e5_score.py`：从 held-out 全集等间隔取 8 个样本。使用显式 `score_layout='heldout'` 复现历史的 `(B=5,N=5)` BF16 布局，与原始 `true` 分数比较，绝对误差阈值仍为 0.01；另记录默认 native 布局与历史分数的实际差异。同时比较 `infer` 与 N=8 candidate 0，阈值 0.02。
2. `e5_smoke_first_n8`、`e5_smoke_score_n8`：blocks_ranking_size episode 1 的 step/arm/object 闭环。
3. `e5_smoke_oracle_n16`：同一场景第一步的 arm/object，每条件 16 个候选。
4. `tests/t_e5_artifacts.py`：核验真实产物形状、选择索引、执行长度、缓存一致性、轨迹重新计算的 follow/demo 标签。

当前实时状态以这些文件为准：

- `implementation/e5_20261022/status.json`：等待资源 / 运行 / 失败 / 完成。
- `implementation/e5_20261022/logs/pipeline.log`：队列事件；各阶段独立日志同目录。
- `implementation/e5_20261022/validation/score.json`、`smoke_artifacts.json`：GPU 验收结果，完成前不存在。
- `eval/results/e5_{first_n8,score_n8,oracle_n16}/status.json`：正式实验进度。
- `implementation/e5_20261022/report.json`、`report.txt`：正式完整实验之后生成的报告。

`validation/report_before_runs.json` 只是验证报告代码可读取历史 E0 的预检结果，其中 E5 样本数为零，不能视为实验结果。

### 首次 GPU 运行失败及修复

首次队列在 T1 失败，未进入正式评测。WebSocket 的 msgpack 解码生成只读 ndarray，`DeltaActions` 又原地减去 state，导致 `output array is read-only`。`op=score` 现先拥有一份可写副本，保护调用方绝对动作，并补充原地变换回归检查。

修复此异常后，直接把单观测 native 分数与历史 held-out 分数比较，8 个样本的最大误差为 0.3125，原 `0.01` 门槛没有通过。独立 GPU 诊断 `tests/t_e5_score_layout.py` 证实：8 个样本按历史 `(B=5,N=5)` 布局全部逐位复现；当前 adapter 与同进程的直接 `(B=1,N=1)` 模型调用也全部逐位相同。差异来自 BF16 在不同矩阵批次布局下的舍入，不是动作变换不同。

因此新增显式 `score_layout='heldout'` 诊断选项，通过重复独立观测和候选并按 5 个分组复现历史布局，不修改权重、分数或容差。默认 `score_layout='native'` 仍按规范的单观测多候选执行，正式 rollout 不使用历史布局模式。跨布局的 `0.01` 一致性不能成立；`score.json` 会明确写出验收布局及 native 的历史差异，不将两者混称为通过。数值诊断原始结果保存在 `validation/readonly_actions_regression/layout.json`。

2026-10-22 修复后的真实 WebSocket 验收已通过：8/8 历史布局分数误差为 0；N=8 candidate 0 与 infer 的最大动作差为 0.007483646，低于 0.02。native 与历史布局的最大差异 0.3125 仍记录在验收文件中。完整实验是否完成仍以状态文件和正式报告为准。

三组真实烟测及产物核验也已全部通过：first 31 条 rollout、score 31 条 rollout、oracle 的 arm/object 各 16 个候选。核验文件为 `validation/smoke_artifacts.json`。本次修复验收使用 GPU 4，三个烟测在 GPU 1/2/3 并行完成；恢复后的正式 first/score 使用规范中的 0–3 / 4–7 分配。此处的“通过”指验收及烟测，不代表正式 160 场景评测或完整 oracle 已完成。

## 启动和续跑

以下命令从 EAE run 根目录运行。队列使用文件锁防止重复启动，等待时不占 GPU。已有任务活跃时不要重复启动；PID 保存在 `pipeline.pid`，实时 PID 也写在 `status.json`。

```bash
setsid nohup ../../../../shared/envs/openpi-fore-v2/bin/python -B -u \
  eval/e5_pipeline.py --gpus 0-7 \
  > implementation/e5_20261022/logs/pipeline.log 2>&1 < /dev/null &
```

运行分配：数值验收用 GPU 0/端口 60200；烟测用 GPU 0/60300；正式 first 用 0–3/60000+gpu，score 用 4–7/60100+gpu，各卡 4 个 worker；oracle 用 0–7/60400+gpu，各卡 2 个 worker，共 16 个并行仿真。所有阶段启动前检查 GPU 进程及端口。其他项目若在等待与启动之间抢占 GPU，需要停止本队列后重新排程。

队列失败后先查看对应日志，修复后使用同一命令续跑；完成的场景/候选自动跳过。不要变更已有结果的 spec 或覆盖 expert cache。数值验收失败不自动放宽容差。

独立生成当前已有结果的报告：

```bash
../../../benchmarks/envs/robotwin-sim/bin/python -B \
  eval/step_bon_report.py --out implementation/e5_20261022/report_partial.json
```

报告会保留完成场景数、预期场景数和跳过场景；未完成的数据不能当作完整 dev8 结论。Stage 3 仍需结合这些结果另行讨论。
