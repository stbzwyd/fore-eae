# 全任务结果逐项表

11 月 20 日追加腕部模型的 50×100 全任务评测。沿用本表 clean、execute50、r0 的冻结场景，四个已测任务合计 206/400，其余 46 项另测。逐任务进度、已完成任务的同场比较与最终总分见[腕部全任务评测快照](../log/WRIST_FULL50_RESULTS.md)。

更新：2026-11-16 10:25 北京时间。

**执行25步原轮：8任务×100场×3模型=2400次执行，已全部完成。**这里的2400与core main_rest的五模型×480是不同的统计汇总，存在结果复用，不能相加当独立样本。

数字均为成功场数/已完成场数；缺失不计失败。差值只用同场景配对结果。上涨、持平和下降全部保留。

## 1. Core 8任务：执行25步，三模型各目标100场

与刚才三任务100场使用同一汇总方式：旧场景20 + 原core20 + main_rest60。已有结果复用，并非重新独立跑100场。本轮8个任务三模型均已满100场。

| 任务 | B0 | 扩大普通 | 扩大瓶颈 | 瓶颈−普通（共同场景） | 状态 |
|---|---:|---:|---:|---|---|
| beat_block_hammer | 91/100 | 94/100 | 95/100 | +1.0pp（100场；5胜/4负） | 三模型均满100 |
| blocks_ranking_size | 53/100 | 37/100 | 35/100 | -2.0pp（100场；21胜/23负） | 三模型均满100 |
| click_alarmclock | 54/100 | 80/100 | 92/100 | +12.0pp（100场；16胜/4负） | 三模型均满100 |
| click_bell | 61/100 | 41/100 | 80/100 | +39.0pp（100场；43胜/4负） | 三模型均满100 |
| handover_block | 76/100 | 80/100 | 72/100 | -8.0pp（100场；10胜/18负） | 三模型均满100 |
| move_can_pot | 67/100 | 81/100 | 82/100 | +1.0pp（100场；9胜/8负） | 三模型均满100 |
| move_pillbottle_pad | 93/100 | 91/100 | 86/100 | -5.0pp（100场；4胜/9负） | 三模型均满100 |
| move_stapler_pad | 36/100 | 55/100 | 44/100 | -11.0pp（100场；20胜/31负） | 三模型均满100 |

## 2. 执行25步整体成绩与追加两轮进度

原轮每个模型都完成8任务×100场。三批20+20+60复用来源保留。

| 模型 | 成功/800 | 成功率 |
|---|---:|---:|
| B0 | 531/800 | 66.38% |
| 扩大普通 | 559/800 | 69.88% |
| 扩大双路 | 586/800 | 73.25% |

扩大双路比扩大普通多27场，+3.375pp。该合计包含明显收益和退化任务，不代表每个任务都提高。

### 追加两轮复测：仅4个下降任务，执行25步

这是另一批2400次执行（4任务×100场×3模型×2轮），不是所有8任务重复。固定原场景，换推理噪声。原轮和两轮分别保留，不用高分覆盖原分数。

| 任务 | 轮次 | B0 | 扩大普通 | 扩大双路 | 配对双路−普通 |
|---|---:|---:|---:|---:|---:|
| handover_block | 1 | 71/100 | 87/100 | 69/100 | -18.0pp（共同100场） |
| handover_block | 2 | 69/100 | 88/100 | 75/100 | -13.0pp（共同100场） |
| move_pillbottle_pad | 1 | 95/100 | 93/100 | 92/100 | -1.0pp（共同100场） |
| move_pillbottle_pad | 2 | 95/100 | 93/100 | 89/100 | -4.0pp（共同100场） |
| move_stapler_pad | 1 | 40/100 | 52/100 | 40/100 | -12.0pp（共同100场） |
| move_stapler_pad | 2 | 36/100 | 51/100 | 45/100 | -6.0pp（共同100场） |
| blocks_ranking_size | 1 | 51/100 | 42/100 | 31/100 | -11.0pp（共同100场） |
| blocks_ranking_size | 2 | 53/100 | 43/100 | 24/100 | -19.0pp（共同100场） |

追加复测已完成 **2400/2400** 次执行。数据源UTC：2026-11-13T06:14:24.909164+00:00。

按用户要求，暂不在这里并列分析小数据与扩大数据；这两轮均已收尾；后续再判断。

新登记的execute50退化复测另计：仅5任务双路各100场，B0和普通引用历史；不混入上面的execute25结果。

## 3. 全50任务×100：执行50步，最终结果

**本节数据更新时间：2026-11-14 06:04（北京时间）。** 保持执行50步；是否另测执行25步，等用户看完再决定。

这是全部50任务、每模型目标5000场。B0复用历史同协议5000场，普通与双路也已全部完成。每格写成功/完成场数。表中双路−普通只取共同完成场景。

### 总进度

| 模型 | 已完成/目标 | 自身已完成中的成功数 |
|---|---:|---:|
| 历史B0 | 5000/5000 | 3496 |
| 扩大普通 | 5000/5000 | 3445 |
| 扩大双路 | 5000/5000 | 3337 |

三模型均已完成相同的50任务×100场，可以比较最终成功率。
目前三模型共同完成：**50个任务×100场**。以下两行均覆盖相同的最终5000场，不是两组独立实验。

| 汇总口径 | 场景数/模型 | B0成功 | 普通成功 | 双路成功 | 双路−普通 |
|---|---:|---:|---:|---:|---:|
| 三模型都满100场的50个任务 | 5000 | 3496 | 3445 | 3337 | -2.16pp |
| 全50任务当前普通/双路共同场景 | 5000 | — | 3445 | 3337 | -2.16pp |

后一行差值的当前配对95%区间为[-3.50, -0.84]pp；全部任务均已满100场，这是每任务等权的最终主结果。

### 全部50任务逐项结果

| 任务 | B0 成功/完成 | 普通 成功/完成 | 双路 成功/完成 | 共同场景数 | 双路−普通 | 进度 |
|---|---:|---:|---:|---:|---:|---|
| adjust_bottle | 99/100 | 100/100 | 97/100 | 100 | -3.0pp | 三模型100场完成 |
| beat_block_hammer | 79/100 | 86/100 | 93/100 | 100 | +7.0pp | 三模型100场完成 |
| blocks_ranking_rgb | 77/100 | 71/100 | 44/100 | 100 | -27.0pp | 三模型100场完成 |
| blocks_ranking_size | 43/100 | 31/100 | 28/100 | 100 | -3.0pp | 三模型100场完成 |
| click_alarmclock | 68/100 | 77/100 | 84/100 | 100 | +7.0pp | 三模型100场完成 |
| click_bell | 48/100 | 37/100 | 66/100 | 100 | +29.0pp | 三模型100场完成 |
| dump_bin_bigbin | 96/100 | 97/100 | 92/100 | 100 | -5.0pp | 三模型100场完成 |
| grab_roller | 98/100 | 98/100 | 98/100 | 100 | +0.0pp | 三模型100场完成 |
| handover_block | 53/100 | 64/100 | 51/100 | 100 | -13.0pp | 三模型100场完成 |
| handover_mic | 98/100 | 96/100 | 84/100 | 100 | -12.0pp | 三模型100场完成 |
| hanging_mug | 13/100 | 12/100 | 13/100 | 100 | +1.0pp | 三模型100场完成 |
| lift_pot | 97/100 | 98/100 | 92/100 | 100 | -6.0pp | 三模型100场完成 |
| move_can_pot | 46/100 | 63/100 | 62/100 | 100 | -1.0pp | 三模型100场完成 |
| move_pillbottle_pad | 46/100 | 56/100 | 42/100 | 100 | -14.0pp | 三模型100场完成 |
| move_playingcard_away | 85/100 | 73/100 | 82/100 | 100 | +9.0pp | 三模型100场完成 |
| move_stapler_pad | 22/100 | 20/100 | 21/100 | 100 | +1.0pp | 三模型100场完成 |
| open_laptop | 92/100 | 86/100 | 85/100 | 100 | -1.0pp | 三模型100场完成 |
| open_microwave | 74/100 | 73/100 | 80/100 | 100 | +7.0pp | 三模型100场完成 |
| pick_diverse_bottles | 59/100 | 72/100 | 51/100 | 100 | -21.0pp | 三模型100场完成 |
| pick_dual_bottles | 68/100 | 81/100 | 64/100 | 100 | -17.0pp | 三模型100场完成 |
| place_a2b_left | 80/100 | 75/100 | 73/100 | 100 | -2.0pp | 三模型100场完成 |
| place_a2b_right | 68/100 | 68/100 | 64/100 | 100 | -4.0pp | 三模型100场完成 |
| place_bread_basket | 61/100 | 62/100 | 59/100 | 100 | -3.0pp | 三模型100场完成 |
| place_bread_skillet | 65/100 | 62/100 | 63/100 | 100 | +1.0pp | 三模型100场完成 |
| place_burger_fries | 95/100 | 91/100 | 84/100 | 100 | -7.0pp | 三模型100场完成 |
| place_can_basket | 45/100 | 67/100 | 58/100 | 100 | -9.0pp | 三模型100场完成 |
| place_cans_plasticbox | 48/100 | 33/100 | 72/100 | 100 | +39.0pp | 三模型100场完成 |
| place_container_plate | 95/100 | 95/100 | 90/100 | 100 | -5.0pp | 三模型100场完成 |
| place_dual_shoes | 68/100 | 51/100 | 58/100 | 100 | +7.0pp | 三模型100场完成 |
| place_empty_cup | 96/100 | 96/100 | 98/100 | 100 | +2.0pp | 三模型100场完成 |
| place_fan | 74/100 | 66/100 | 59/100 | 100 | -7.0pp | 三模型100场完成 |
| place_mouse_pad | 31/100 | 27/100 | 36/100 | 100 | +9.0pp | 三模型100场完成 |
| place_object_basket | 74/100 | 72/100 | 80/100 | 100 | +8.0pp | 三模型100场完成 |
| place_object_scale | 74/100 | 72/100 | 66/100 | 100 | -6.0pp | 三模型100场完成 |
| place_object_stand | 90/100 | 89/100 | 83/100 | 100 | -6.0pp | 三模型100场完成 |
| place_phone_stand | 62/100 | 64/100 | 63/100 | 100 | -1.0pp | 三模型100场完成 |
| place_shoe | 79/100 | 83/100 | 69/100 | 100 | -14.0pp | 三模型100场完成 |
| press_stapler | 85/100 | 71/100 | 83/100 | 100 | +12.0pp | 三模型100场完成 |
| put_bottles_dustbin | 77/100 | 71/100 | 59/100 | 100 | -12.0pp | 三模型100场完成 |
| put_object_cabinet | 38/100 | 43/100 | 39/100 | 100 | -4.0pp | 三模型100场完成 |
| rotate_qrcode | 85/100 | 78/100 | 77/100 | 100 | -1.0pp | 三模型100场完成 |
| scan_object | 44/100 | 38/100 | 44/100 | 100 | +6.0pp | 三模型100场完成 |
| shake_bottle | 100/100 | 100/100 | 100/100 | 100 | +0.0pp | 三模型100场完成 |
| shake_bottle_horizontally | 99/100 | 100/100 | 100/100 | 100 | +0.0pp | 三模型100场完成 |
| stack_blocks_three | 60/100 | 55/100 | 24/100 | 100 | -31.0pp | 三模型100场完成 |
| stack_blocks_two | 90/100 | 89/100 | 70/100 | 100 | -19.0pp | 三模型100场完成 |
| stack_bowls_three | 77/100 | 60/100 | 70/100 | 100 | +10.0pp | 三模型100场完成 |
| stack_bowls_two | 92/100 | 92/100 | 84/100 | 100 | -8.0pp | 三模型100场完成 |
| stamp_seal | 49/100 | 43/100 | 43/100 | 100 | +0.0pp | 三模型100场完成 |
| turn_switch | 34/100 | 41/100 | 40/100 | 100 | -1.0pp | 三模型100场完成 |

仅双路补跑的5个退化任务另存于 `validation/hist50_decline_repeat_20261113/REPORT.md`；其新分数不替换本表原轮。执行25结果保留在第1–2节，不与本表合并。

来源：`validation/scaleup50_x100_20261112/REPORT.json`，SHA256 `cf961573bad25c31da9941abdbe6d30454fd24c1b9b4fb522822fab805963f9f`。

### 完整方法对B0：用户指定主比较

B0是官方π0.5经RoboTwin标准50任务数据微调约30000步的本地模型；扩大双路从B0出发，加入CF并继续1000+9000步训练、采用双路结构。这个对比衡量整套方案的净效果，不单独归因于结构；普通结构对照继续保留。

| 比较范围（执行50步） | 同场景数 | B0成功率 | 双路成功率 | 双路−B0 |
|---|---:|---:|---:|---:|
| 两者满100场的50个任务 | 5000 | 3496/5000（69.92%） | 3337/5000（66.74%） | -3.18pp |
| 全50任务当前已配对场景 | 5000 | 3496/5000（69.92%） | 3337/5000（66.74%） | -3.18pp |

两行均已覆盖最终5000场：扩大双路比B0低3.18pp，比同配方普通结构低2.16pp。局部任务提升未转化为全50任务平均提升。

| 已满100场任务 | B0 /100 | 双路 /100 | 双路−B0 |
|---|---:|---:|---:|
| adjust_bottle | 99 | 97 | -2pp |
| beat_block_hammer | 79 | 93 | +14pp |
| blocks_ranking_rgb | 77 | 44 | -33pp |
| blocks_ranking_size | 43 | 28 | -15pp |
| click_alarmclock | 68 | 84 | +16pp |
| click_bell | 48 | 66 | +18pp |
| dump_bin_bigbin | 96 | 92 | -4pp |
| grab_roller | 98 | 98 | +0pp |
| handover_block | 53 | 51 | -2pp |
| handover_mic | 98 | 84 | -14pp |
| hanging_mug | 13 | 13 | +0pp |
| lift_pot | 97 | 92 | -5pp |
| move_can_pot | 46 | 62 | +16pp |
| move_pillbottle_pad | 46 | 42 | -4pp |
| move_playingcard_away | 85 | 82 | -3pp |
| move_stapler_pad | 22 | 21 | -1pp |
| open_laptop | 92 | 85 | -7pp |
| open_microwave | 74 | 80 | +6pp |
| pick_diverse_bottles | 59 | 51 | -8pp |
| pick_dual_bottles | 68 | 64 | -4pp |
| place_a2b_left | 80 | 73 | -7pp |
| place_a2b_right | 68 | 64 | -4pp |
| place_bread_basket | 61 | 59 | -2pp |
| place_bread_skillet | 65 | 63 | -2pp |
| place_burger_fries | 95 | 84 | -11pp |
| place_can_basket | 45 | 58 | +13pp |
| place_cans_plasticbox | 48 | 72 | +24pp |
| place_container_plate | 95 | 90 | -5pp |
| place_dual_shoes | 68 | 58 | -10pp |
| place_empty_cup | 96 | 98 | +2pp |
| place_fan | 74 | 59 | -15pp |
| place_mouse_pad | 31 | 36 | +5pp |
| place_object_basket | 74 | 80 | +6pp |
| place_object_scale | 74 | 66 | -8pp |
| place_object_stand | 90 | 83 | -7pp |
| place_phone_stand | 62 | 63 | +1pp |
| place_shoe | 79 | 69 | -10pp |
| press_stapler | 85 | 83 | -2pp |
| put_bottles_dustbin | 77 | 59 | -18pp |
| put_object_cabinet | 38 | 39 | +1pp |
| rotate_qrcode | 85 | 77 | -8pp |
| scan_object | 44 | 44 | +0pp |
| shake_bottle | 100 | 100 | +0pp |
| shake_bottle_horizontally | 99 | 100 | +1pp |
| stack_blocks_three | 60 | 24 | -36pp |
| stack_blocks_two | 90 | 70 | -20pp |
| stack_bowls_three | 77 | 70 | -7pp |
| stack_bowls_two | 92 | 84 | -8pp |
| stamp_seal | 49 | 43 | -6pp |
| turn_switch | 34 | 40 | +6pp |

core8执行25步原轮另为B0 531/800、双路586/800，+6.875pp；其场景范围和执行方式不同，不与这里执行50步的全任务结果混为一个总分。

## 4. 如何看这张表

- 按铃、按闹钟是当前core100最明显的增益；锤子接近天花板，瓶颈对普通只有1pp。
- 交接、移动物体等任务也有持平或下降，不能把三个选定任务的增益推成全50任务普遍增益。
- 最终全50任务结论用两模型各100场完整结果；第3节已经更新为全部任务各100场的最终结果。
- 本次仅CPU汇总，没有新增训练、评测、改成功判据或删除失败结果。

## 来源与复现

- core100冻结场景：`eval/scene_manifest_20261029_100pt/panels/`。
- core三任务已完成100场：`validation/core_three100_20261112/REPORT.json`。
- core新增60场：`validation/core_mainrest480_20261112/MANIFEST.json`。
- 旧场景20场：`validation/exec25_oldscene_20261111/MANIFEST.json`。
- 原core20场根路径：`validation/core_protocol_review_20261112/REPORT.json` 的 `original_core_roots`。
- 全50任务：`validation/scaleup50_x100_20261112/REPORT.json`。
- 本快照逐场来源和SHA：`validation/all_task_tables_20261112/SNAPSHOT.json`。
- 更新命令（在E目录）：`python3 eval/all_task_tables_20261112/summarize.py`。

<!-- hist50-bn-repeat-live -->
## 执行50步：仅双路复测最终结果

更新UTC：2026-11-13T20:16:10.292570+00:00
用户最新要求只复测双路。B0与普通引用之前相同100场景的已有eval；两者未补跑。双路使用新推理噪声rep1，因此“新双路−旧普通”是跨噪声参考，不标成同噪声配对结果。原双路分数保留，不择优替换。

| 任务 | 历史B0/100 | 历史普通/100 | 原双路/100 | 新双路成功/已完成 | 满100后新双路−旧普通 |
|---|---:|---:|---:|---:|---:|
| blocks_ranking_rgb | 77 | 71 | 44 | 49/100 | -22pp |
| handover_block | 53 | 64 | 51 | 41/100 | -23pp |
| handover_mic | 98 | 96 | 84 | 88/100 | -8pp |
| move_pillbottle_pad | 46 | 56 | 42 | 48/100 | -8pp |
| pick_diverse_bottles | 59 | 72 | 51 | 46/100 | -26pp |

5个任务各100场均已完成。复测有升有降，未普遍恢复；不择优替换原轮。未新增第三轮或全50任务执行25评测。

<!-- selected17-review-20261116 -->
## 5. 用户指定17个任务：主结果与复测核对

整理时间：2026-11-16 10:35 北京时间。以下均为扩大普通与扩大双路，固定训练checkpoint；主表执行50步，每项100场。差值单位pp。

| 任务 | B0 /100 | 普通 /100 | 双路原轮 /100 | 双路−B0 | 双路−普通 | 双路执行50复测 /100 | 执行25追加复测 |
|---|---:|---:|---:|---:|---:|---:|---|
| blocks_ranking_rgb | 77 | 71 | 44 | -33 | -27 | 49 | 无本批追加复测 |
| blocks_ranking_size | 43 | 31 | 28 | -15 | -3 | 未补跑 | 三模型各2轮，见下表 |
| handover_block | 53 | 64 | 51 | -2 | -13 | 41 | 三模型各2轮，见下表 |
| handover_mic | 98 | 96 | 84 | -14 | -12 | 88 | 无本批追加复测 |
| lift_pot | 97 | 98 | 92 | -5 | -6 | 未补跑 | 无本批追加复测 |
| move_pillbottle_pad | 46 | 56 | 42 | -4 | -14 | 48 | 三模型各2轮，见下表 |
| pick_diverse_bottles | 59 | 72 | 51 | -8 | -21 | 46 | 无本批追加复测 |
| pick_dual_bottles | 68 | 81 | 64 | -4 | -17 | 未补跑 | 无本批追加复测 |
| place_burger_fries | 95 | 91 | 84 | -11 | -7 | 未补跑 | 无本批追加复测 |
| place_can_basket | 45 | 67 | 58 | +13 | -9 | 未补跑 | 无本批追加复测 |
| place_fan | 74 | 66 | 59 | -15 | -7 | 未补跑 | 无本批追加复测 |
| place_object_scale | 74 | 72 | 66 | -8 | -6 | 未补跑 | 无本批追加复测 |
| place_object_stand | 90 | 89 | 83 | -7 | -6 | 未补跑 | 无本批追加复测 |
| place_shoe | 79 | 83 | 69 | -10 | -14 | 未补跑 | 无本批追加复测 |
| put_bottles_dustbin | 77 | 71 | 59 | -18 | -12 | 未补跑 | 无本批追加复测 |
| stack_blocks_three | 60 | 55 | 24 | -36 | -31 | 未补跑 | 无本批追加复测 |
| stack_blocks_two | 90 | 89 | 70 | -20 | -19 | 未补跑 | 无本批追加复测 |

### 哪些确实重新跑过

- 执行50、仅双路补1轮：RGB排序、积木交接、麦克风交接、移动药瓶、抓不同瓶子，共5个任务。B0与普通没有补跑，仍引用历史原轮。
- 执行25、三模型各补2轮：大小排序、积木交接、移动药瓶，共3个任务。积木交接和药瓶与前一组重叠，因此这17项中共有6个任务做过上述追加复测，另外11项没有这两批追加复测。
- 两轮只是同一100场景的新推理噪声，不是新训练seed或200个独立场景。执行25的结果不能直接替换执行50主表。

| 任务（执行25） | 复测轮次 | B0 /100 | 普通 /100 | 双路 /100 | 双路−普通 pp |
|---|---:|---:|---:|---:|---:|
| handover_block | 1 | 71 | 87 | 69 | -18 |
| handover_block | 2 | 69 | 88 | 75 | -13 |
| move_pillbottle_pad | 1 | 95 | 93 | 92 | -1 |
| move_pillbottle_pad | 2 | 95 | 93 | 89 | -4 |
| blocks_ranking_size | 1 | 51 | 42 | 31 | -11 |
| blocks_ranking_size | 2 | 53 | 43 | 24 | -19 |

### 读表结论

- 这些任务并非都对B0大幅下降：place_can_basket双路58对B0 45，是+13pp，但低于普通67（−9pp）。handover_block、药瓶、双瓶分别对B0为−2、−4、−4pp，对普通的差距更大。
- 执行50复测：RGB 44→49、麦克风84→88、药瓶42→48有所恢复；积木交接51→41、不同瓶子51→46反而下降。没有普遍恢复。
- 本节仅汇总已有结果，没有新开评测。所有原轮与复测均保留，不以最高分替换原轮。

来源：`validation/scaleup50_x100_20261112/REPORT.json`；`validation/hist50_decline_repeat_20261113/REPORT.json`；`validation/core_decline_repeats_20261112/REPORT.json`。


<!-- user-selected-case-link-20261116 -->
另见用户要求的[主表之外：B0/普通worst case与瓶颈best case](SELECTED_WORST_BEST_CASES_20261116.md)：任务排名、同场景三模型视频及独立rep1进度。主表原数字不变。


<!-- rep1-complete-backfill-20261116 -->
## 2026-11-16 新噪声复测：完成后自动回填

每5分钟检查一次，仅两模型同任务均完成100场时追加；原轮结果保留。扩大普通与扩大双路均为s42，execute50，评测噪声rep1，A100-1/2；其中5项双路复用已完成rep1（来源机器以原记录为准）。B0本轮未复测，不将历史B0冒充rep1。进行中进度见 [运行看板](../task_runing.md)，跨轮最低/最高另见 [案例表](SELECTED_WORST_BEST_CASES_20261116.md)。

<!-- rep1-complete-20261116:pick_diverse_bottles -->
### pick_diverse_bottles · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|pick_diverse_bottles|73|46|-27|3/30|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__pick_diverse_bottles_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/hist50_decline_repeat_20261113/results/expanded_bn/histdecline_expanded_bn__pick_diverse_bottles_r1/summary.json`。

<!-- rep1-complete-20261116:pick_dual_bottles -->
### pick_dual_bottles · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|pick_dual_bottles|88|68|-20|2/22|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__pick_dual_bottles_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__pick_dual_bottles_r1/summary.json`。

<!-- rep1-complete-20261116:move_pillbottle_pad -->
### move_pillbottle_pad · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|move_pillbottle_pad|58|48|-10|9/19|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__move_pillbottle_pad_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/hist50_decline_repeat_20261113/results/expanded_bn/histdecline_expanded_bn__move_pillbottle_pad_r1/summary.json`。

<!-- rep1-complete-20261116:click_bell -->
### click_bell · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|click_bell|34|71|+37|38/1|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__click_bell_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__click_bell_r1/summary.json`。

<!-- rep1-complete-20261116:handover_mic -->
### handover_mic · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|handover_mic|91|88|-3|6/9|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__handover_mic_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/hist50_decline_repeat_20261113/results/expanded_bn/histdecline_expanded_bn__handover_mic_r1/summary.json`。

<!-- rep1-complete-20261116:stack_blocks_two -->
### stack_blocks_two · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|stack_blocks_two|81|80|-1|10/11|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__stack_blocks_two_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__stack_blocks_two_r1/summary.json`。

<!-- rep1-complete-20261116:press_stapler -->
### press_stapler · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|press_stapler|76|86|+10|16/6|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__press_stapler_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__press_stapler_r1/summary.json`。

<!-- rep1-complete-20261116:handover_block -->
### handover_block · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|handover_block|53|41|-12|9/21|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__handover_block_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/hist50_decline_repeat_20261113/results/expanded_bn/histdecline_expanded_bn__handover_block_r1/summary.json`。

<!-- rep1-complete-20261116:blocks_ranking_rgb -->
### blocks_ranking_rgb · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|blocks_ranking_rgb|67|49|-18|15/33|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__blocks_ranking_rgb_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/hist50_decline_repeat_20261113/results/expanded_bn/histdecline_expanded_bn__blocks_ranking_rgb_r1/summary.json`。

<!-- rep1-complete-20261116:place_cans_plasticbox -->
### place_cans_plasticbox · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|place_cans_plasticbox|39|71|+32|38/6|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__place_cans_plasticbox_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__place_cans_plasticbox_r1/summary.json`。

<!-- rep1-complete-20261116:stack_blocks_three -->
### stack_blocks_three · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|stack_blocks_three|51|20|-31|8/39|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__stack_blocks_three_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__stack_blocks_three_r1/summary.json`。

<!-- rep1-complete-20261116:stack_bowls_three -->
### stack_bowls_three · rep1 完整100场

|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|
|---|---:|---:|---:|---:|
|stack_bowls_three|62|67|+5|22/17|

来源：普通 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_plain/bigdiff_expanded_plain__stack_bowls_three_r1/summary.json`；双路 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/bigdiff_rep1_20261116/results/expanded_bn/bigdiff_expanded_bn__stack_bowls_three_r1/summary.json`。
