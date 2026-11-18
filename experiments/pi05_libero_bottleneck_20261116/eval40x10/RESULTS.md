# LIBERO 任务成功率

| 模型 | Spatial | Object | Goal | Long | 四套平均 | 本机已测 |
|---|---:|---:|---:|---:|---:|---:|
| π0.5 LIBERO，openpi 公布 | 98.8% | 98.2% | 98.0% | 92.4% | 96.85% | — |
| 双路，A100-3 | 98% | 100% | 96% | 92% | 96.50% | 400/400 |
| 官方 π0.5 LIBERO，A100-3 | 100% | 98% | 98% | 90% | 96.50% | 400/400 |
| 双路减 openpi 公布值 | -0.80 pp | +1.80 pp | -2.00 pp | -0.40 pp | -0.35 pp | — |
| 双路减同场官方权重 | -2.00 pp | +2.00 pp | -2.00 pp | +2.00 pp | +0.00 pp | — |

## 同一初态与噪声下的逐场比较

| 套件 | 场数 | 两者成功 | 仅双路成功 | 仅官方成功 | 两者失败 |
|---|---:|---:|---:|---:|---:|
| libero_spatial | 100 | 98 | 0 | 2 | 0 |
| libero_object | 100 | 98 | 2 | 0 | 0 |
| libero_goal | 100 | 95 | 1 | 3 | 1 |
| libero_10 | 100 | 86 | 6 | 4 | 4 |
| 合计 | 400 | 377 | 9 | 9 | 5 |

本机每套 10 个任务，每任务 10 个初态。两模型逐场共用初态和噪声。每套满 100 场显示成功率，四套满 400 场显示平均和差值。

公开参照采用 Physical Intelligence 发布的 LIBERO 微调 30k 权重成绩。其脚本默认每任务 50 场，四套共 2000 场；发布表未单列场数。[openpi 结果](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero#results) · [评测脚本](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)

LeRobot 的评测指南使用每任务 10 场；其公开的 π0.5 成绩来自额外微调 6000 步的权重。[LeRobot 评测说明](https://huggingface.co/docs/lerobot/libero#reproducing-published-results)
