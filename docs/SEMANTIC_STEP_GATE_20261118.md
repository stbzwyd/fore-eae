| 旧改序·接触修复批 | 模型 | 首次抓对／已完成 | 进度 | changed_success |
|---|---|---|---|---|
| stack_blocks_three | B0 | 6/50 | 50/50 | 旧切换器，无效 |
| stack_blocks_three | 扩大普通 | 49/50 | 50/50 | 旧切换器，无效 |
| stack_blocks_three | 扩大双路 | 49/49 | 49/50 | 旧切换器，无效 |
| blocks_ranking_rgb | B0 | 10/50 | 50/50 | 旧切换器，无效 |
| blocks_ranking_rgb | 扩大普通 | 50/50 | 50/50 | 旧切换器，无效 |
| blocks_ranking_rgb | 扩大双路 | 50/50 | 50/50 | 旧切换器，无效 |

北京时间 2026-11-18 19:36。首次抓对要求指定手和物体同时正确，分母为所有已完成的场景。

### 语义切换器下的模型表现

| 改序任务 | 模型 | 官方成功 | first_grasp | changed_success | default_success（终态） | default_ever（曾做到） | 逐步抓对／计划抓取 | 进度 |
|---|---|---|---|---|---|---|---|---|
| stack_blocks_three | B0 | 5/34 | 3/34 | 0/34 | 2/34 | 5/34 | 41/102 | 34/50 |
| stack_blocks_three | 扩大普通 | — | — | — | — | — | — | 0/50 |
| stack_blocks_three | 扩大双路 | — | — | — | — | — | — | 0/50 |
| blocks_ranking_rgb | B0 | — | — | — | — | — | — | 0/50 |
| blocks_ranking_rgb | 扩大普通 | — | — | — | — | — | — | 0/50 |
| blocks_ranking_rgb | 扩大双路 | — | — | — | — | — | — | 0/50 |

RGB 改序原批次的后两条摆放命令只说「放在旁边」，终局按蓝、绿、红从左到右判分。首抓单列；终局分数包含对未明说摆放方向的推断。方向明确版使用独立批次。

| 指令条件 | 任务 | 模型 | 官方成功／已完成 | 进度 | 复用原 taskcmd 场次 |
|---|---|---|---|---|---|
| goalstep | stack_blocks_three | 扩大普通 | — | 0/50 | 0 |
| goalstep | stack_blocks_three | 扩大双路 | — | 0/50 | 0 |
| goalstep | blocks_ranking_rgb | 扩大普通 | — | 0/50 | 0 |
| goalstep | blocks_ranking_rgb | 扩大双路 | — | 0/50 | 0 |
| goalstep | pick_diverse_bottles | 扩大普通 | — | 0/50 | 0 |
| goalstep | pick_diverse_bottles | 扩大双路 | — | 0/50 | 0 |
| goalstep | pick_dual_bottles | 扩大普通 | — | 0/50 | 0 |
| goalstep | pick_dual_bottles | 扩大双路 | — | 0/50 | 0 |
| goalstep | click_bell | 扩大普通 | — | 0/50 | 0 |
| goalstep | click_bell | 扩大双路 | — | 0/50 | 0 |
| taskcmd | stack_blocks_three | 扩大普通 | 7/20 | 20/50 | 20 |
| taskcmd | stack_blocks_three | 扩大双路 | 5/20 | 20/50 | 20 |
| taskcmd | blocks_ranking_rgb | 扩大普通 | 13/20 | 20/50 | 20 |
| taskcmd | blocks_ranking_rgb | 扩大双路 | 9/20 | 20/50 | 20 |
| taskcmd | pick_diverse_bottles | 扩大普通 | 11/20 | 20/50 | 20 |
| taskcmd | pick_diverse_bottles | 扩大双路 | 7/20 | 20/50 | 20 |
| taskcmd | pick_dual_bottles | 扩大普通 | 15/20 | 20/50 | 20 |
| taskcmd | pick_dual_bottles | 扩大双路 | 12/20 | 20/50 | 20 |
| taskcmd | click_bell | 扩大普通 | 13/20 | 20/50 | 20 |
| taskcmd | click_bell | 扩大双路 | 14/20 | 20/50 | 20 |

### 双路减普通，同场景配对

| 条件 | 任务 | 指标 | 共同场景 | 配对差 pp | 场景 bootstrap 95% CI，pp |
|---|---|---|---|---|---|
| reorder_contact_v2 | stack_blocks_three | first_grasp | 49 | +2.0 | [+0.0, +6.1] |
| reorder_contact_v2 | blocks_ranking_rgb | first_grasp | 50 | +0.0 | [+0.0, +0.0] |
| taskcmd | stack_blocks_three | official | 20 | -10.0 | [-35.0, +15.0] |
| taskcmd | blocks_ranking_rgb | official | 20 | -20.0 | [-45.0, +5.0] |
| taskcmd | pick_diverse_bottles | official | 20 | -20.0 | [-45.0, +0.0] |
| taskcmd | pick_dual_bottles | official | 20 | -15.0 | [-35.0, +5.0] |
| taskcmd | click_bell | official | 20 | +5.0 | [-10.0, +20.0] |

### 失败场次最后停留的动词

| 条件 | 任务 | 模型 | 失败场次 | 终点动词（同一步的动词合并） |
|---|---|---|---|---|
| reorder | stack_blocks_three | B0 | 34 | grasp 12，grasp+retract 9，lift 2，place 11 |

复合步骤逐动作复核。每场在卡住的整步内逐动作检查两只手；退回项分别统计发出开爪指令且末端实际抬高 4 cm，以及仅靠 30 动作超时放行。

- reorder / stack_blocks_three / B0：全程未满足 left grasp 4 场；全程未满足 right grasp 5 场。退回判定：仅超时放行 7 场；开爪指令且末端抬高达标 2 场。

改序按改后序列成功统计失败。taskcmd 全程使用固定指令，停步动词为 n/a。

### 专家验收和旧轨迹复判

| 任务 | 全部步骤及官方成功 | 已回放 | 要求 |
|---|---|---|---|
| stack_blocks_three | 10 | 10 | 10 |
| blocks_ranking_rgb | 10 | 10 | 10 |
| pick_diverse_bottles | 10 | 10 | 10 |

| 旧批 | 任务 | 模型 | 轨迹 | 旧末步卡住、新谓词真 | 旧末步卡住、新谓词假 | 测量缺失 | 无停留末步 |
|---|---|---|---|---|---|---|---|
| reorder_contact_v2 | blocks_ranking_rgb | B0 | 50 | 10 | 1 | 38 | 1 |
| reorder_contact_v2 | blocks_ranking_rgb | expanded_bn | 49 | 26 | 17 | 4 | 2 |
| reorder_contact_v2 | blocks_ranking_rgb | expanded_plain | 49 | 38 | 7 | 4 | 0 |
| reorder_contact_v2 | stack_blocks_three | B0 | 49 | 3 | 3 | 43 | 0 |
| reorder_contact_v2 | stack_blocks_three | expanded_bn | 48 | 43 | 2 | 2 | 1 |
| reorder_contact_v2 | stack_blocks_three | expanded_plain | 49 | 35 | 7 | 5 | 2 |
| stepcmd500 | blocks_ranking_rgb | expanded_bn | 50 | 18 | 19 | 10 | 3 |
| stepcmd500 | blocks_ranking_rgb | expanded_plain | 50 | 36 | 13 | 0 | 1 |
| stepcmd500 | click_bell | expanded_bn | 50 | 0 | 0 | 0 | 50 |
| stepcmd500 | click_bell | expanded_plain | 50 | 0 | 0 | 1 | 49 |
| stepcmd500 | pick_diverse_bottles | expanded_bn | 50 | 1 | 5 | 36 | 8 |
| stepcmd500 | pick_diverse_bottles | expanded_plain | 50 | 15 | 6 | 16 | 13 |
| stepcmd500 | pick_dual_bottles | expanded_bn | 50 | 0 | 2 | 41 | 7 |
| stepcmd500 | pick_dual_bottles | expanded_plain | 50 | 0 | 5 | 24 | 21 |
| stepcmd500 | stack_blocks_three | expanded_bn | 50 | 32 | 9 | 5 | 4 |
| stepcmd500 | stack_blocks_three | expanded_plain | 50 | 26 | 12 | 0 | 12 |

每场全部步骤的提前满足次数见 [离线复判](../validation/semantic_step_gate_20261118/OFFLINE_REPORT.md)。

### 当前读数

旧改序首抓正确，积木两任务三模型共同场景为B0 16/99、扩大普通 98/99、扩大双路 99/99。
