# FORE / EAE: π0.5 RoboTwin 步骤检查与步骤跟随实验代码

这是"规划器 → VLA → 反馈"智能体闭环的前置论文所用代码。基座是 RoboTwin 自带的 openpi π0.5 JAX 实现
（`pi05_aloha_full_base`），对照策略 B0 是 clean50×50 训练 30K 步的 checkpoint。

研究主线的变化：
1. FORE / EAE：在 action expert 里加入动作条件下的效果预测 (foresight) query，用预测与实际视觉变化之间的残差检测失败、触发重规划。
2. 步骤检查 token（定稿主线）：在 action expert 里加入 check token，输出 {指令一致性, 步骤进度, 步骤完成}，用于 best-of-N 选择以及向规划器汇报。
3. 阶段 3：用反事实专家演示（换手臂、换物体或换目标的步骤指令，由 RoboTwin 专家实际执行）训练策略跟随细粒度步骤指令。

## 目录

| 路径 | 内容 |
|---|---|
| `code/pi05/` | openpi π0.5 的 fork（RoboTwin `policy/pi05` @264b426e），所有模型和数据改动都在这里 |
| `training/` | 训练入口 `eae_config.py`（变体、冻结规则、Stage A/B），特征预计算，阶段 3 数据打包 `build_cf_demos.py` |
| `eval/` | 策略服务 `eae_serve.py`、仿真 worker `eae_run.py`、多 GPU 调度 `eae_launch.py`；E0 用 `step_eval.py`；还有各类报告和排队脚本 |
| `tests/` | 正确性检查（权重冻结、LoRA 门控等价、数据通路等），附 `*_results.json` 结果 |
| `docs/` | 设计文档 `IDEA.md`，以及给其他实现者写的 E5 说明 |
| `versions/` | 每个版本的说明：改了什么、为什么改、结果如何 |

不进 git 的内容（体积大，或属于运行产物）：checkpoints、features、data、logs、`eval/results`、`eval/calib`、
`eval/step_annotations`（可用 `eval/step_annotate.py` 重新生成）、`training/cf_demos`（可用 `training/build_cf_demos.py` 重新生成）、
`validation`、`implementation/`（GPT agent 的 E5 运行目录）。

## 实验定义

- **E0 步骤指令跟随**：`eae_launch.py --arm step --execute 25`，dev8 的 8 个任务 × 20 个官方评测场景。每个演示步骤先用专家回放到该步骤的起点，
  然后让策略分别在以下指令下执行：task（任务级指令）、step（真实步骤描述）、arm（换手臂）、object（换物体或目标）、motion。
  指标：success（完成了演示步骤；对反事实指令来说，这表示指令被忽略）、arm_follow（被指令的手臂末端移动 >5 cm，且比演示手臂移动得多）、
  object_follow（更接近被指令的物体）。
- **E1 任务成功率**：`eae_launch.py --arm fixed --execute 25`，dev8 × 20 回合，使用任务级指令。B0 为 103/160。

## 版本
| 版本 | 内容 |
|---|---|
| [v0](versions/v0.md) | fork RoboTwin policy/pi05 |
| [v1](versions/v1.md) | EAE：动作条件 foresight query + 对比效果损失 |
| [v2](versions/v2.md) | 可选的 GELU MLP foresight 头 |
| [v3](versions/v3.md) | 步骤检查 token（check）+ 只作用于 check token 的 LoRA（check_qlora）+ 完整评测栈 |
| [v4](versions/v4.md) | 阶段 3：用反事实专家演示训练步骤指令跟随 |
| [v5](versions/v5.md) | 对照组、E1 复测、G1/G2 门槛实验、细粒度指令重新对焦（motion 判定、E0 协议问题、闭环挑选） |
