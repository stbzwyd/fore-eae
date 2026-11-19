# LIBERO-Plus Spatial 官方权重对照

表内最近一场完成于北京时间 2026-11-19 10:21。每个变体使用一个固定初态，每个模型各测一次。

| Spatial 扰动 | 计划场次 | 双路 | 官方 π0.5 同场实测 | 双路减官方（pp） | 论文 π0.5 | 双路减论文（pp） |
|---|---:|---:|---:|---:|---:|---:|
| 背景纹理 | 258 | 252/258（97.7%） | 待测 | 待两组跑满 | 95.7% | +2.0 |
| 机器人初始姿态 | 350 | 251/350（71.7%） | 待测 | 待两组跑满 | 82.6% | -10.9 |

同场实测使用 A100-3、相同的 Plus 指令、初始状态和噪声种子，每 5 个动作重新调用策略。双路使用标准 LIBERO 训练 30,000 步的 checkpoint，官方列使用 OpenPI 发布的 π0.5 LIBERO 权重。两者均零样本评测 Plus。[本轮评测登记](../experiments/pi05_libero_bottleneck_20261116/eval_plus/REGISTRATION.json)

论文参照取《Seeing Realism from Simulation》表 3 的 π0.5「Ori.」列。作者用原始 LIBERO 数据微调 30,000 步，在 Spatial 的 2,402 个变体上测试。最后一列是与论文百分比的算术差。[原论文表 3](https://arxiv.org/html/2605.02757v1#S4.T3)

LIBERO-Plus 官方榜列出了 π0 和 π0-FAST，π0.5 的这两项采用上表的同场实测作对照。[LIBERO-Plus 官方榜](https://github.com/sylvestf/LIBERO-plus#-libero-plus-benchmark-leaderboard)
