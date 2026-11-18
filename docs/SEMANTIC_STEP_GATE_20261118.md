## 整任务指令加当前步骤，更新于北京时间 2026-11-18 22:38

| 任务 | 扩大普通成功／已测 | 扩大双路成功／已测 | 已完成（普通 / 双路，各50） | 配对场景 | 双路减普通 pp [95% CI] |
|---|---|---|---|---|---|
| stack_blocks_three | 9/19 | 1/14 | 19 / 14 | 14 | -35.7 [-64.3, +0.0] |
| blocks_ranking_rgb | 8/17 | 10/18 | 17 / 18 | 17 | +11.8 [-11.8, +35.3] |
| pick_diverse_bottles | 31/50 | 24/48 | 50 / 48 | 48 | -10.4 [-27.1, +6.2] |
| pick_dual_bottles | 43/50 | 13/17 | 50 / 17 | 17 | -5.9 [-29.4, +17.6] |
| click_bell | — | — | 0 / 0 | 0 | — |

按铃专家验收 FAIL，通过 0/10 场（要求 10/10）。扩大普通、扩大双路两个按铃模型格均排除。 [验收回执](../validation/semantic_step_gate_20261118/BELL_EXPERT_ACCEPTANCE.json)

按完成时间的前三场共 12 次策略调用，含离散机器人状态的命令输入逐场范围为 98–114、98–114、96–112 token，上限 200，截断 0 次。采用已保存的实际状态与命令在 CPU 复算服务端预处理。 [逐次读数](../validation/semantic_step_gate_20261118/PROMPT_TOKENS_FIRST3.json)

taskcmd 固定每 50 个动作调用策略。goalstep 在步骤推进时立即重规划。只有四个掉点任务的正式配对差距明显收窄时，才启用已登记的 taskcmd_replan，在固定指令下按同一语义切换规则重规划。

同一场景在两种命令、两种模型均有结果时纳入下表。区间以场景为单位配对 bootstrap。

| 任务 | 四组共同场景 | 逐步命令 普通 · 双路 | 逐步差 pp [95% CI] | 整任务命令 普通 · 双路 | 整任务差 pp [95% CI] | 逐步差减整任务差 pp [95% CI] |
|---|---|---|---|---|---|---|
| stack_blocks_three | 14 | 6/14 · 1/14 | -35.7 [-64.3, +0.0] | 5/14 · 2/14 | -21.4 [-50.0, +7.1] | -14.3 [-64.3, +35.7] |
| blocks_ranking_rgb | 17 | 8/17 · 10/17 | +11.8 [-11.8, +35.3] | 12/17 · 7/17 | -29.4 [-58.8, +0.0] | +41.2 [+11.8, +70.6] |
| pick_diverse_bottles | 20 | 12/20 · 7/20 | -25.0 [-50.0, +0.0] | 11/20 · 7/20 | -20.0 [-45.0, +0.0] | -5.0 [-30.0, +25.0] |
| pick_dual_bottles | 17 | 14/17 · 13/17 | -5.9 [-29.4, +17.6] | 13/17 · 10/17 | -17.6 [-41.2, +5.9] | +11.8 [-17.6, +41.2] |
| click_bell | 0 | — | — | — | — | — |

### 改序闭环

| 批次 | 任务 | 模型 | 官方成功 | 首次抓对 | 改序成功 | 默认序列成功 | 遵从抓取／计划抓取 | 进度 |
|---|---|---|---|---|---|---|---|---|
| reorder | stack_blocks_three | 扩大普通 | 0/3 | 3/3 | 0/3 | 0/3 | 7/9 | 3/50 |
| reorder | stack_blocks_three | 扩大双路 | 0/4 | 4/4 | 0/4 | 0/4 | 8/12 | 4/50 |
| reorder_rgb_directional_v1 | blocks_ranking_rgb | 扩大普通 | — | — | — | — | — | 0/50 |
| reorder_rgb_directional_v1 | blocks_ranking_rgb | 扩大双路 | — | — | — | — | — | 0/50 |

### 只计首次抓取的历史批次

| 批次 | 任务 | 模型 | 首次抓对／已测 | 原始完成数 | 口径 |
|---|---|---|---|---|---|
| reorder_contact_v2 | stack_blocks_three | B0 | 6/50 | 50 | 旧接触批，仅首抓 |
| reorder_contact_v2 | stack_blocks_three | 扩大普通 | 49/50 | 50 | 旧接触批，仅首抓 |
| reorder_contact_v2 | stack_blocks_three | 扩大双路 | 50/50 | 50 | 旧接触批，仅首抓 |
| reorder_contact_v2 | blocks_ranking_rgb | B0 | 10/50 | 50 | 旧接触批，仅首抓 |
| reorder_contact_v2 | blocks_ranking_rgb | 扩大普通 | 50/50 | 50 | 旧接触批，仅首抓 |
| reorder_contact_v2 | blocks_ranking_rgb | 扩大双路 | 50/50 | 50 | 旧接触批，仅首抓 |
| reorder | stack_blocks_three | B0 | 3/37 | 37 | B0 已冻结，仅首抓 |
| reorder | blocks_ranking_rgb | B0 | 0/3 | 3 | 原 RGB 措辞有歧义，仅首抓 |
| reorder | blocks_ranking_rgb | 扩大普通 | 4/4 | 4 | 原 RGB 措辞有歧义，仅首抓 |
| reorder | blocks_ranking_rgb | 扩大双路 | 3/3 | 3 | 原 RGB 措辞有歧义，仅首抓 |

旧接触批的 changed_success 标为「旧切换器，无效」。原语义 RGB 使用「旁边」措辞。方向明确的 RGB 使用独立批次。

### 同场景叠块几何

等待扩大普通与扩大双路分别达到 30 场。当前已完成 3 和 4 场。

### 双路减普通，同场景配对

| 条件 | 任务 | 指标 | 共同场景 | 配对差 pp | 场景 bootstrap 95% CI，pp |
|---|---|---|---|---|---|
| reorder_contact_v2 | stack_blocks_three | first_grasp | 50 | +2.0 | [+0.0, +6.0] |
| reorder_contact_v2 | blocks_ranking_rgb | first_grasp | 50 | +0.0 | [+0.0, +0.0] |
| reorder | stack_blocks_three | official | 3 | +0.0 | [+0.0, +0.0] |
| reorder | stack_blocks_three | changed_success | 3 | +0.0 | [+0.0, +0.0] |
| reorder | stack_blocks_three | default_success | 3 | +0.0 | [+0.0, +0.0] |
| reorder | stack_blocks_three | first_grasp | 3 | +0.0 | [+0.0, +0.0] |
| reorder | stack_blocks_three | default_ever | 3 | +0.0 | [+0.0, +0.0] |
| reorder | blocks_ranking_rgb | first_grasp | 3 | +0.0 | [+0.0, +0.0] |
| goalstep | stack_blocks_three | official | 14 | -35.7 | [-64.3, +0.0] |
| goalstep | blocks_ranking_rgb | official | 17 | +11.8 | [-11.8, +35.3] |
| goalstep | pick_diverse_bottles | official | 48 | -10.4 | [-27.1, +6.2] |
| goalstep | pick_dual_bottles | official | 17 | -5.9 | [-29.4, +17.6] |
| taskcmd | stack_blocks_three | official | 20 | -10.0 | [-35.0, +15.0] |
| taskcmd | blocks_ranking_rgb | official | 20 | -20.0 | [-45.0, +5.0] |
| taskcmd | pick_diverse_bottles | official | 20 | -20.0 | [-45.0, +0.0] |
| taskcmd | pick_dual_bottles | official | 20 | -15.0 | [-35.0, +5.0] |
| taskcmd | click_bell | official | 20 | +5.0 | [-10.0, +20.0] |
| goalstep−taskcmd | stack_blocks_three | 交互项 | 14 | -14.3 | [-64.3, +35.7] |
| goalstep−taskcmd | blocks_ranking_rgb | 交互项 | 17 | +41.2 | [+11.8, +70.6] |
| goalstep−taskcmd | pick_diverse_bottles | 交互项 | 20 | -5.0 | [-30.0, +25.0] |
| goalstep−taskcmd | pick_dual_bottles | 交互项 | 17 | +11.8 | [-17.6, +41.2] |

### 失败场次最后停留的动词

| 条件 | 任务 | 模型 | 失败场次 | 终点动词（同一步的动词合并） |
|---|---|---|---|---|
| reorder | stack_blocks_three | 扩大普通 | 3 | place 3 |
| reorder | stack_blocks_three | 扩大双路 | 4 | grasp 1，lift 1，place 2 |
| goalstep | stack_blocks_three | 扩大普通 | 10 | grasp 2，lift 3，place 5 |
| goalstep | stack_blocks_three | 扩大双路 | 13 | grasp 2，lift 5，place 6 |
| goalstep | blocks_ranking_rgb | 扩大普通 | 9 | grasp 4，grasp+retract 1，lift 2，走完步骤后任务失败 2 |
| goalstep | blocks_ranking_rgb | 扩大双路 | 8 | grasp 3，lift 2，走完步骤后任务失败 3 |
| goalstep | pick_diverse_bottles | 扩大普通 | 19 | grasp 8，lift 11 |
| goalstep | pick_diverse_bottles | 扩大双路 | 24 | grasp 13，lift 11 |
| goalstep | pick_dual_bottles | 扩大普通 | 7 | grasp 4，lift 3 |
| goalstep | pick_dual_bottles | 扩大双路 | 4 | grasp 2，lift 2 |

复合步骤逐动作复核。每场在卡住的整步内逐动作检查两只手；退回项分别统计发出开爪指令且末端实际抬高 4 cm，以及仅靠 30 动作超时放行。

- goalstep / blocks_ranking_rgb / 扩大普通：全程未满足 left grasp 1 场。退回判定：仅超时放行 1 场。
- goalstep / pick_diverse_bottles / 扩大普通：全程未满足 left grasp 2 场；全程未满足 left lift 6 场；全程未满足 right grasp 6 场；全程未满足 right lift 5 场。
- goalstep / pick_diverse_bottles / 扩大双路：两手各曾满足，时间未重合 2 场；全程未满足 left grasp 8 场；全程未满足 left lift 6 场；全程未满足 right grasp 5 场；全程未满足 right lift 3 场。
- goalstep / pick_dual_bottles / 扩大普通：两手各曾满足，时间未重合 1 场；全程未满足 left grasp 2 场；全程未满足 left lift 2 场；全程未满足 right grasp 2 场。
- goalstep / pick_dual_bottles / 扩大双路：全程未满足 left grasp 1 场；全程未满足 left lift 1 场；全程未满足 right grasp 1 场；全程未满足 right lift 1 场。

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
| reorder_contact_v2 | blocks_ranking_rgb | expanded_bn | 50 | 27 | 17 | 4 | 2 |
| reorder_contact_v2 | blocks_ranking_rgb | expanded_plain | 50 | 39 | 7 | 4 | 0 |
| reorder_contact_v2 | stack_blocks_three | B0 | 50 | 3 | 3 | 44 | 0 |
| reorder_contact_v2 | stack_blocks_three | expanded_bn | 50 | 45 | 2 | 2 | 1 |
| reorder_contact_v2 | stack_blocks_three | expanded_plain | 50 | 35 | 7 | 6 | 2 |
| stepcmd500 | blocks_ranking_rgb | expanded_bn | 50 | 18 | 19 | 10 | 3 |
| stepcmd500 | blocks_ranking_rgb | expanded_plain | 50 | 36 | 13 | 0 | 1 |
| stepcmd500 | click_bell | expanded_bn | 50 | 0 | 0 | 0 | 50 |
| stepcmd500 | click_bell | expanded_plain | 50 | 0 | 0 | 1 | 49 |
| stepcmd500 | pick_diverse_bottles | expanded_bn | 50 | 1 | 5 | 36 | 8 |
| stepcmd500 | pick_diverse_bottles | expanded_plain | 50 | 26 | 11 | 0 | 13 |
| stepcmd500 | pick_dual_bottles | expanded_bn | 50 | 0 | 2 | 41 | 7 |
| stepcmd500 | pick_dual_bottles | expanded_plain | 50 | 7 | 7 | 15 | 21 |
| stepcmd500 | stack_blocks_three | expanded_bn | 50 | 32 | 9 | 5 | 4 |
| stepcmd500 | stack_blocks_three | expanded_plain | 50 | 26 | 12 | 0 | 12 |

每场全部步骤的提前满足次数见 [离线复判](../validation/semantic_step_gate_20261118/OFFLINE_REPORT.md)。

### 当前读数

旧改序首抓正确，积木两任务对应模型共同场景为B0 16/100、扩大普通 99/100、扩大双路 100/100。

语义切换器改序成功，积木两任务对应模型共同场景为扩大普通 0/3、扩大双路 0/3。
