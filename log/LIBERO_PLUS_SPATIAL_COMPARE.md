# LIBERO-Plus Spatial 官方权重对照

表内最近一场完成于北京时间 2026-11-19 11:31。每个变体使用一个固定初态，每个模型各测一次。

| Spatial 扰动 | 计划场次 | 双路 | 官方 π0.5 同场实测 | 双路减官方（pp） | 论文 π0.5 | 双路减论文（pp） |
|---|---:|---:|---:|---:|---:|---:|
| 背景纹理 | 258 | 252/258（97.7%） | 待测 | 待两组跑满 | 95.7% | +2.0 |
| 相机视角 | 376 | 292/376（77.7%） | 待测 | 待两组跑满 | 79.3% | -1.6 |
| 指令措辞 | 390 | 357/390（91.5%） | 待测 | 待两组跑满 | 90.0% | +1.5 |
| 光照 | 292 | 291/292（99.7%） | 待测 | 待两组跑满 | 94.5% | +5.2 |
| 物体布局 | 385 | 376/385（97.7%） | 待测 | 待两组跑满 | 97.9% | -0.2 |
| 机器人初始姿态 | 350 | 251/350（71.7%） | 待测 | 待两组跑满 | 82.6% | -10.9 |
| 传感器噪声 | 351 | 312/351（88.9%） | 待测 | 待两组跑满 | 91.2% | -2.3 |
| Spatial 全部 | 2402 | 2131/2402（88.7%） | 待测 | 待两组跑满 | 89.8% | -1.1 |

同场实测使用 A100-3、相同的 Plus 指令、初始状态和噪声种子，每 5 个动作重新调用策略。双路使用标准 LIBERO 训练 30,000 步的 checkpoint，官方列使用 OpenPI 发布的 π0.5 LIBERO 权重。两者均零样本评测 Plus。[本轮评测登记](../experiments/pi05_libero_bottleneck_20261116/eval_plus/REGISTRATION.json)

论文参照取《Seeing Realism from Simulation》表 3 的 π0.5「Ori.」列。作者用原始 LIBERO 数据微调 30,000 步，在 Spatial 的 2,402 个变体上测试。双路总计按场次汇总，论文总计取原表报告的 89.8%。最后一列是与论文百分比的算术差。[原论文表 3](https://arxiv.org/html/2605.02757v1#S4.T3)

《ELAN4D》表 1 另报 π0.5 在 Spatial、Object、Goal、Long 四套件的成功率依次为 79.9%、87.8%、69.0%、64.9%。Spatial 的 79.9% 和上表 89.8% 来自两篇独立论文。[ELAN4D 表 1](https://arxiv.org/html/2605.30484v1#S4.T1) · [本机分套件汇总](../experiments/pi05_libero_bottleneck_20261116/eval_plus/RESULTS.md)

完整四套件共 10,030 个变体。《Do World Action Models Generalize Better than VLAs?》表 4 用官方公开 JAX π0.5 权重测得全套件成功率 85.7%。[原论文表 4](https://arxiv.org/html/2603.22078v5#S3.T4)

LIBERO-Plus 官方榜给出 π0 的全套件成绩 53.6%、π0-FAST 的成绩 61.6%。榜上未列 π0.5。[LIBERO-Plus 官方榜](https://github.com/sylvestf/LIBERO-plus#-libero-plus-benchmark-leaderboard)
