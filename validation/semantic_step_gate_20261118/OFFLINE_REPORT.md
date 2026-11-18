| 旧批次 | 任务 | 模型 | 已复核 | 末步卡住且新谓词满足 | 末步卡住且未满足 | 末步缺接触等信息 | 没有被卡的末步动作 | 任何步骤先满足的场数 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| reorder_contact_v2 | blocks_ranking_rgb | B0 | 19 | 2 | 0 | 16 | 1 | 2 |
| reorder_contact_v2 | blocks_ranking_rgb | expanded_bn | 17 | 6 | 8 | 2 | 1 | 7 |
| reorder_contact_v2 | blocks_ranking_rgb | expanded_plain | 17 | 11 | 5 | 1 | 0 | 14 |
| reorder_contact_v2 | stack_blocks_three | B0 | 18 | 1 | 0 | 17 | 0 | 1 |
| reorder_contact_v2 | stack_blocks_three | expanded_bn | 17 | 15 | 1 | 1 | 0 | 16 |
| reorder_contact_v2 | stack_blocks_three | expanded_plain | 18 | 15 | 1 | 1 | 1 | 17 |
| stepcmd500 | blocks_ranking_rgb | expanded_bn | 50 | 18 | 19 | 10 | 3 | 23 |
| stepcmd500 | blocks_ranking_rgb | expanded_plain | 50 | 30 | 11 | 8 | 1 | 36 |
| stepcmd500 | click_bell | expanded_bn | 50 | 0 | 0 | 0 | 50 | 0 |
| stepcmd500 | click_bell | expanded_plain | 50 | 0 | 0 | 1 | 49 | 0 |
| stepcmd500 | pick_diverse_bottles | expanded_bn | 50 | 0 | 5 | 37 | 8 | 0 |
| stepcmd500 | pick_diverse_bottles | expanded_plain | 50 | 0 | 3 | 34 | 13 | 0 |
| stepcmd500 | pick_dual_bottles | expanded_bn | 50 | 0 | 2 | 41 | 7 | 0 |
| stepcmd500 | pick_dual_bottles | expanded_plain | 50 | 0 | 5 | 24 | 21 | 0 |
| stepcmd500 | stack_blocks_three | expanded_bn | 50 | 32 | 9 | 5 | 4 | 37 |
| stepcmd500 | stack_blocks_three | expanded_plain | 50 | 18 | 11 | 9 | 12 | 37 |

快照 2026-11-18T06:15:59Z。原 stepcmd 已落盘 500/500，修复接触版旧切换器已落盘 106/300。
末步栏逐场检查旧切换器停留的最后一步。末列还包含旧切换器后来才放行的步骤。每场的步数、首次满足动作号与缺证动作数见 OFFLINE_REPORT.json。
