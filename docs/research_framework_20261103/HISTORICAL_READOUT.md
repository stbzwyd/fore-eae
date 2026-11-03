# 历史实验：改变与保持分开看

生成时间：2026-11-03T06:06:29.783611+00:00。本次仅复用旧报告和只读统计，不训练、不改队列。

最明确的结论：已有实验并非全失败。CF 数据、push、press、E4 高权重、CFG 和 CRAFT 都在特定指令上有真实正证据；它们的迁移范围、种子复现和执行代价不同。push 的旧两种子实验甚至同时改善了目标动作和标准整任务，不能被后续另一批失败覆盖。标准任务不涨不是否决方法的理由；目标指令做对且保持可接受，才是当前主张。

## 口径

三类互斥：新命令做对 F（含 both），仅旧动作 O 且非 F，两者都不是。both 另附；未判定和技术失败不塞进“两者都不是”。E0 的旧动作多为原步骤完成条件代理，不等于 BAS 类整任务“完成旧任务”。换手中 both 可以很多。这里不重命名旧指标、不补造缺失值。

174/116 与180/118、638与658不是同一面板；不同机器与批次不拼成排行榜。JSON 保留每个结果的机器、批次、种子和源 SHA。

## 各家族可复用证据

| 家族 | 正证据 | 保持代价或边界 | 当前能支持的判断 |
|---|---|---|---|
| B0 / ctrl / CF v1 / CF v2 | A100 main4: ctrl→v2 arm4→96/106, object13→89/97; H20 G4 ctrl→v2 s42 arm4→91/102, object11→83/90; v2 s43 arm87/102, object87/90. | Original-step A100 ctrl627→v2628/658. Standard whole-task must be read in its independent batch; changed-command whole-task original-hand joint success has a separate cost. | CF demonstrations markedly improve demonstrated arm/object alternatives; effect replicated across training seeds and evaluation settings. |
| PCC | ctrl+PCC suppresses many old grasp completions and increases push17→25/174. v2+PCC s43 motion37→45/290. | v2+PCC s42 motion45→32/290, s43 opposite; pooled preregistered motion -0.86pp, CI[-3.45,+1.55]. | Negative registered main result; old-action suppression and correct alternative generation are separable. |
| ckNCE | Arm91→97/102; motion45→50/290. Historical motion-original proxy drops markedly. | Motion following gain small; one training seed; original-step/whole-task preservation not reconstructed here. | Auxiliary instruction discrimination can change behavior without establishing a robust correct-motion benefit. |
| Private grasp→push demonstrations | Matched v2→push s42:18→70/174; s43:28→65/174. Two-seed delta+25.57pp, CI[19.83,31.32]. Remaining26→24/116 and32→36/116. | Whole-task s42 194→203/320; s43 213→236/320 (+7.19pp); no aggregate penalty in this experiment. s42 neither33→104/174 despite correct18→70. | A genuine positive: correct replacement action and aggregate standard-task success can improve together. Two-seed targeted learning is established. |
| Press→raise demonstrations | s42 press→raise1→10/18; s43 0→8 and1→5 in separate reported repetitions. Some s43 arm/object improvement accompanies the targeted gain. | A100 s43 fixed batch original160+screen2160: whole221→199/320 (-6.875pp), pairedCI[-12.1875,-1.5625],29wins51losses. Grasp→push can decline. | A second directly demonstrated verb transition can improve; preservation is not automatic. |
| E1 bridge v1 | H20-4 s42 arm82→94/102,12wins0losses (+11.76pp). | s42 motion90→77/290,step618→608/638,whole112→109/160. s43 arm85→83/102 (rep0),85→84(rep1); whole108→110. Both seeds whole220→219/320. | Concrete seed42 arm benefit with near-preserved aggregate task execution. |
| E1 bridge v2 temporal/position | A100 fixed panel rep0 arm86→88/106,push59→66/180; rep1 arm85→85,push65→68. | rep0 remaining29→27/118,step634→624/658; rep1 remaining30→27,step637→635. Whole original100/160,screen2105/160; paired baseline in attached paired files. | Small, panel-specific changes in one training seed. |
| E2 common-input paired FM | Object86→88/90; arm82→82/102. | push59→55/174,remaining31→29/116,step618→606/638,whole112→111/160. | This concrete same-data loss did not improve targeted following in exploratory seed42. |
| E3 subtask text auxiliary CE | Object86→87/90; remaining31→32/116 (small). | arm82→82,step618→604/638; whole112→94/160 (-11.25pp). | This training-only auxiliary CE recipe does not establish following gain and harms execution. |
| E4 anchored preference weight0.1 | Arm82→100/102 (+17.65pp), strongest historical arm signal in this batch. | step618→613/638, push59→51/174,remaining31→29/116,whole112→76/160 (-22.5pp). | A loss can strongly improve a fine-grained command response; this weight does not preserve normal task execution. |
| E4 anchored preference weight0.02 | Arm82→84/102;push59→60/174;step618→619/638. | Whole112→110/160, remaining31→28/116; most high-weight arm gain disappears. | Weight sweep shows a real responsiveness/preservation tradeoff for this recipe. |
| CFG without instruction-drop training | H20-4 fixed panel scale2: s42push63→89/180,s43push82→117/180; original-action proxy already0 for push in both controls. | Remaining33→30/118 and31→25. Same-batch whole scale1/1.25/1.5/2: s42 107/102/94/98; s43 112/100/104/95. | Inference changes can increase correct instructed push without weight updates; no tested scale meets<=5pp whole-task drop in both seeds. |
| 10% instruction-drop training / CFG | A100 fixed rep0 arm86→94/106,remaining29→37/118;rep1 arm85→89,remaining30→34. | A100 step634→626 and637→627; push59→60 and65→50; whole original98/160,screen2105/160. H20 scan stopped; partial evaluations are explicitly retained, not treated as completed failure rates. | Some step panels improve; training unconditional branch alone does not establish balanced CFG benefit. |
| FORE near-v15 on official pi05 | Whole-task FM104,AUX105,FS103,each/160 in H20-3 batch. | No established whole-task gain; interval compatible with small effects. | Forecast/auxiliary integration in this tested implementation does not show task-level benefit. |
| CRAFT4000 | H20-4 dev80×2noise,trainingseed42: arm78→97/98;push60→85/180;release→close0→20/20; both release and close correct improves0→9/20. | Object endpoint99→44/102;originalstep643→445/658;remaining25→24/118. E1 snapshot119 matchedFM72vsCRAFT28 (partial, not final160). | The model genuinely changes some command-conditioned responses; aggregate average hides gains and severe losses. |

每一行的不能推出什么、原始文件和 ledger 行号见 [HISTORICAL_EVIDENCE.json](HISTORICAL_EVIDENCE.json)。英文记录逐项保留精确数值，避免重写源报告。

## 已有三分类，不是“之前都没统计”

| 实验 / 面板 | 基线：新 / 旧 / 两者都不 | 方法：新 / 旧 / 两者都不 | 含义 |
|---|---:|---:|---|
| push s42，抓→推174 | 18 / 123 / 33 | 70 / 0 / 104 | 正确推确实增加52；同时 neither 大增，不能只报旧动作清零。 |
| push s42，全部motion290 | 44 / 167 / 79 | 94 / 34 / 162 | 直接监督有收益，尚有大量未被新旧成功条件解释的轨迹。 |
| CFG2 s42，抓→推180 | 63 / 0 / 117 | 89 / 0 / 91 | 旧动作本已为0，收益不能概括为“只是压旧动作”。 |
| CFG2 s43，抓→推180 | 82 / 0 / 98 | 117 / 0 / 63 | 两seed推的正确率都上升；其余动作和整任务代价另列。 |

下面逐模型列出 G4 的同一 motion 可判定面板，以及 CRAFT 的逐动词三分类；完整 arm/object/未判定信息保留在 JSON。

| 批次 / 模型 / 面板 | n | 新正确 | 仅旧动作 | neither | both | 未判定 |
|---|---:|---:|---:|---:|---:|---:|
| G4_historical / ctrl / motion_judged | 290 | 37 | 221 | 32 | 0 | 0 |
| G4_historical / ctrlpcc / motion_judged | 290 | 45 | 148 | 97 | 0 | 0 |
| G4_historical / v2 / motion_judged | 290 | 45 | 174 | 71 | 0 | 0 |
| G4_historical / cknce / motion_judged | 290 | 50 | 123 | 117 | 0 | 0 |
| G4_historical / v2_s43 / motion_judged | 290 | 37 | 157 | 96 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r0 / grasp->push | 90 | 29 | 0 | 61 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r0 / grasp->push | 90 | 42 | 0 | 48 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r0 / hover->grasp | 10 | 10 | 0 | 0 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r0 / hover->grasp | 10 | 1 | 4 | 5 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r0 / press->raise | 9 | 0 | 0 | 9 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r0 / press->raise | 9 | 0 | 6 | 3 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r0 / raise->press | 30 | 3 | 8 | 19 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r0 / raise->press | 30 | 0 | 25 | 5 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r0 / release->close | 10 | 0 | 10 | 0 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r0 / release->close | 10 | 10 | 0 | 0 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r1 / grasp->push | 90 | 31 | 0 | 59 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r1 / grasp->push | 90 | 43 | 1 | 46 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r1 / hover->grasp | 10 | 10 | 0 | 0 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r1 / hover->grasp | 10 | 3 | 2 | 5 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r1 / press->raise | 9 | 0 | 0 | 9 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r1 / press->raise | 9 | 0 | 4 | 5 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r1 / raise->press | 30 | 2 | 7 | 21 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r1 / raise->press | 30 | 0 | 24 | 6 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_fm42_e0_r1 / release->close | 10 | 0 | 10 | 0 | 0 | 0 |
| CRAFT4000 / craftdev_20261101_obj14_full_4000_e0_r1 / release->close | 10 | 10 | 0 | 0 | 0 | 0 |

## 从步骤跟随到完整变体任务

expanded variant 固定60场，须同时满足任务完成及指定手。ctrl s42 换手任务完成50/60、指定手0、联合0；ctrl s43联合0。FM42 联合14/60、FM43 16/60；桥15/60、E4.02 15/60。原手联合分别 ctrl42 51、ctrl43 46、FM42 41、FM43 42、桥41、E4.02 40。这里显示 CF 把细粒度跟随转为一部分完整变体成功，也显示原手流程有代价；桥和E4.02在这组未超过FM。专家换手仅53/60完成运行、20/60联合成功，专家规划失败不能直接宣称物理不可行；完整三列及unknown见JSON。

## 研究上保留什么

1. 保留正结果的具体范围：学会被示范的替代动作、E4 的强换手、CFG 的推增益、CRAFT 的换手/推及部分双命令选择性都是真实证据。
2. 保留反例：PCC的预登记主结果为负；桥的换手收益未跨seed复现；CRAFT并未保住执行；neither不能当成功。不能把这些反例扩展成“所有损失无效”或“任何新动作都不可能”。
3. 当前问题可以收敛为：在改善换命令后正确行为时，如何保住原执行。内部旁路与末端残差对照能复用这些证据；本报告不提出新训练臂，也不要求把所有动作都做到很高才承认局部贡献。
4. 既有三分类足以支持第一版机制图；缺的是若干方法逐行三分类的统一重算，不能写成旧实验全部没有统计。

## 来源与限制

- [push 两seed正式摘要](../../validation/motion_push_behavior_20261027/TWO_SEED_READBACK_20261027T0800Z.json)、[push三分类](../../validation/motion_push_behavior_20261027/S42_RESULTS.json)、[E1逐任务原CSV](../../validation/status_20261028/current_review/root/push_whole_task_by_task.csv)。
- [G4 已有分类报告](../../validation/mechanism_20261026/analysis_20261026T0640Z/analysis.json)、[CFG完整分类](../../validation/cfg_stop_20261101/MOTION_CLASSIFICATION.json)、[CRAFT dev4000](../../validation/craft_recovery_20261102/status_20261103_1104/behavior/CRAFT4000_DEV_E0.json)。
- push s42原快照 source_host 为H20-4，后补总账将整个motion_data批写H20-3；数字一致但机器标签有来源冲突。E1按原CSV/H20-3保留；不据此混机器。
- 本文件的CRAFT E1是2026-11-03T03:xxZ快照119共同场景，不冒充当前完整160场。
- 非目标动词无提升是本面板结果，不能改成不存在普遍迁移能力的定理；缺失正确示范是候选原因，不是排除任务失败的理由。


## 2026-11-03 14:10 北京追加：CRAFT4000整任务最终结果

上午119场的原快照保留。现已完成160场严格配对：FM98/160，CRAFT30/160，−42.5pp，CRAFT11赢79输。click_bell8→10/20为局部正向，其余7任务下降。0abort/技术失败。最终来源：[E1_FINAL_PAIRED.json](../../validation/craft_recovery_20261102/status_20261103_1410/E1_FINAL_PAIRED.json)。这些结果更新完整执行代价，不改已保存的E0正负发现或研究问题。
