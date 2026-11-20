# RoboTwin 腕部双路 50 任务整任务补评

本页为发布快照。实验机的 `fore/log/WRIST_FULL50_RESULTS.md` 每五分钟刷新。快照时间为北京时间 2026-11-20 10:27。本表读取每个任务已落盘的逐场结果。

同一腕部模型 sup_s42 第 3000 步，clean、r0，每次执行 50 步。原四任务复用 206/400；首关门槛为 231/400，原判定保留。本次独立补评其余 46 个任务，每个任务使用历史主表的 100 个场景。

| 评测范围 | 已完成场次 | 已完成任务 | 腕部成功数 |
|---|---:|---:|---:|
| 原四任务（复用） | 400/400 | 4/4 | 206/400 |
| 其余 46 个任务（新评测） | 74/4600 | 0/46 | 62/74 |
| 全 50 任务 | 474/5000 | 4/50 | 满 5000 场后汇总 |

## 新增任务的同场涨跌

每行仅统计腕部已出结果的同一组场景，三模型共用任务、场景种子、指令和 r0 噪声规则。跑满 100 场的任务排在前面，其余按已测场数排列。差值单位为百分点。

| 任务 | 已测 /100 | 腕部成功 | 原双路成功 | plain 成功 | 腕部 − 原双路 | 腕部 − plain |
|---|---:|---:|---:|---:|---:|---:|
| move_playingcard_away | 7/100 | 7 | 7 | 7 | +0.0 | +0.0 |
| click_bell | 5/100 | 4 | 3 | 2 | +20.0 | +40.0 |
| grab_roller | 5/100 | 5 | 5 | 4 | +0.0 | +20.0 |
| adjust_bottle | 4/100 | 4 | 4 | 4 | +0.0 | +0.0 |
| beat_block_hammer | 4/100 | 4 | 4 | 4 | +0.0 | +0.0 |
| click_alarmclock | 4/100 | 3 | 3 | 3 | +0.0 | +0.0 |
| handover_mic | 4/100 | 4 | 4 | 4 | +0.0 | +0.0 |
| move_can_pot | 4/100 | 3 | 1 | 4 | +50.0 | -25.0 |
| move_pillbottle_pad | 4/100 | 3 | 2 | 3 | +25.0 | +0.0 |
| move_stapler_pad | 4/100 | 2 | 1 | 1 | +25.0 | +25.0 |
| place_a2b_right | 4/100 | 3 | 4 | 2 | -25.0 | +25.0 |
| place_bread_skillet | 4/100 | 4 | 3 | 3 | +25.0 | +25.0 |
| dump_bin_bigbin | 3/100 | 3 | 3 | 3 | +0.0 | +0.0 |
| lift_pot | 3/100 | 2 | 2 | 2 | +0.0 | +0.0 |
| place_a2b_left | 3/100 | 2 | 2 | 2 | +0.0 | +0.0 |
| place_burger_fries | 3/100 | 3 | 3 | 3 | +0.0 | +0.0 |
| open_microwave | 2/100 | 2 | 2 | 1 | +0.0 | +50.0 |
| place_bread_basket | 2/100 | 2 | 2 | 2 | +0.0 | +0.0 |
| blocks_ranking_size | 1/100 | 1 | 0 | 1 | +100.0 | +0.0 |
| handover_block | 1/100 | 0 | 0 | 0 | +0.0 | +0.0 |
| hanging_mug | 1/100 | 0 | 0 | 0 | +0.0 | +0.0 |
| open_laptop | 1/100 | 1 | 0 | 1 | +100.0 | +0.0 |
| place_can_basket | 1/100 | 0 | 1 | 1 | -100.0 | -100.0 |

本轮已返回的 74 场合计，腕部 62 次成功，原双路 56 次，plain 57 次。各任务返回速度不同，50 任务总分按完整任务集汇总。

## 全量同协议对照

| 模型 | 成功数 / 5000 | 成功率 | 腕部相对该模型 |
|---|---:|---:|---:|
| B0 | 3496/5000 | 69.92% | 待全量完成 |
| 扩大 plain | 3445/5000 | 68.90% | 待全量完成 |
| 扩大原双路 | 3337/5000 | 66.74% | 待全量完成 |

## 逐任务成功数

| 任务 | 来源 | 腕部成功 / 已测 | B0 /100 | plain /100 | 原双路 /100 | 腕部 − plain | 腕部 − 原双路 |
|---|---|---:|---:|---:|---:|---:|---:|
| adjust_bottle | 补评 | 4/4 | 99 | 100 | 97 | — | — |
| beat_block_hammer | 补评 | 4/4 | 79 | 86 | 93 | — | — |
| blocks_ranking_rgb | 复用 | 55/100 | 77 | 71 | 44 | -16pp | +11pp |
| blocks_ranking_size | 补评 | 1/1 | 43 | 31 | 28 | — | — |
| click_alarmclock | 补评 | 3/4 | 68 | 77 | 84 | — | — |
| click_bell | 补评 | 4/5 | 48 | 37 | 66 | — | — |
| dump_bin_bigbin | 补评 | 3/3 | 96 | 97 | 92 | — | — |
| grab_roller | 补评 | 5/5 | 98 | 98 | 98 | — | — |
| handover_block | 补评 | 0/1 | 53 | 64 | 51 | — | — |
| handover_mic | 补评 | 4/4 | 98 | 96 | 84 | — | — |
| hanging_mug | 补评 | 0/1 | 13 | 12 | 13 | — | — |
| lift_pot | 补评 | 2/3 | 97 | 98 | 92 | — | — |
| move_can_pot | 补评 | 3/4 | 46 | 63 | 62 | — | — |
| move_pillbottle_pad | 补评 | 3/4 | 46 | 56 | 42 | — | — |
| move_playingcard_away | 补评 | 7/7 | 85 | 73 | 82 | — | — |
| move_stapler_pad | 补评 | 2/4 | 22 | 20 | 21 | — | — |
| open_laptop | 补评 | 1/1 | 92 | 86 | 85 | — | — |
| open_microwave | 补评 | 2/2 | 74 | 73 | 80 | — | — |
| pick_diverse_bottles | 复用 | 56/100 | 59 | 72 | 51 | -16pp | +5pp |
| pick_dual_bottles | 复用 | 70/100 | 68 | 81 | 64 | -11pp | +6pp |
| place_a2b_left | 补评 | 2/3 | 80 | 75 | 73 | — | — |
| place_a2b_right | 补评 | 3/4 | 68 | 68 | 64 | — | — |
| place_bread_basket | 补评 | 2/2 | 61 | 62 | 59 | — | — |
| place_bread_skillet | 补评 | 4/4 | 65 | 62 | 63 | — | — |
| place_burger_fries | 补评 | 3/3 | 95 | 91 | 84 | — | — |
| place_can_basket | 补评 | 0/1 | 45 | 67 | 58 | — | — |
| place_cans_plasticbox | 补评 | — | 48 | 33 | 72 | — | — |
| place_container_plate | 补评 | — | 95 | 95 | 90 | — | — |
| place_dual_shoes | 补评 | — | 68 | 51 | 58 | — | — |
| place_empty_cup | 补评 | — | 96 | 96 | 98 | — | — |
| place_fan | 补评 | — | 74 | 66 | 59 | — | — |
| place_mouse_pad | 补评 | — | 31 | 27 | 36 | — | — |
| place_object_basket | 补评 | — | 74 | 72 | 80 | — | — |
| place_object_scale | 补评 | — | 74 | 72 | 66 | — | — |
| place_object_stand | 补评 | — | 90 | 89 | 83 | — | — |
| place_phone_stand | 补评 | — | 62 | 64 | 63 | — | — |
| place_shoe | 补评 | — | 79 | 83 | 69 | — | — |
| press_stapler | 补评 | — | 85 | 71 | 83 | — | — |
| put_bottles_dustbin | 补评 | — | 77 | 71 | 59 | — | — |
| put_object_cabinet | 补评 | — | 38 | 43 | 39 | — | — |
| rotate_qrcode | 补评 | — | 85 | 78 | 77 | — | — |
| scan_object | 补评 | — | 44 | 38 | 44 | — | — |
| shake_bottle | 补评 | — | 100 | 100 | 100 | — | — |
| shake_bottle_horizontally | 补评 | — | 99 | 100 | 100 | — | — |
| stack_blocks_three | 复用 | 25/100 | 60 | 55 | 24 | -30pp | +1pp |
| stack_blocks_two | 补评 | — | 90 | 89 | 70 | — | — |
| stack_bowls_three | 补评 | — | 77 | 60 | 70 | — | — |
| stack_bowls_two | 补评 | — | 92 | 92 | 84 | — | — |
| stamp_seal | 补评 | — | 49 | 43 | 43 | — | — |
| turn_switch | 补评 | — | 34 | 41 | 40 | — | — |

[本轮登记](../training/supplement_20261119/full50_20261120/REGISTRATION.json) · [原四项结果](WRIST_RESULTS.md) · [历史 50 任务同场对照](../docs/ALL_TASK_RESULTS_20261112.md)
