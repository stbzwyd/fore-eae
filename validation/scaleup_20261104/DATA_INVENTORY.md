# 扩大训练数据清点与已冻结的第一批（2026-11-04）

结论：基础数据从来不只 8 个任务，而是 **50 个 RoboTwin 任务 × 50 回合 = 2500 回合、549787 帧**。当前限制在反事实数据覆盖。继续同一个简单瓶颈 / FM 配对比较，不增加新方法。

## 当前实际数据

| 数据 | 场景 / 段数 | 内容 |
|---|---:|---|
| 原基础 LeRobot | 50 任务 × 50 回合 | 14 维真实动作，50 Hz；`meta.total_tasks=2408` 是指令条目数，不是物理任务数 |
| 原 CF `dev8_ep0_29` | 8 任务 × 30 私有场景；1517 段、73955 帧 | 原步骤1076、换手158、换物体283 |
| **当前瓶颈 / FM 的 CF 包** | **1627 段、82800 帧** | 原步骤1131、换手158、换物体283、抓→推55 |
| press 扩包（当前瓶颈未使用） | 1687 段、83600 帧 | 另加30对按→抬：click_alarmclock10、click_bell20 |

当前 CF 包含496个反事实段，其中495个有同组原动作；346个起点组具有原动作与反事实动作。不能把1627段写成1627个独立反事实对。原8任务训练场景使用私有panel的episode0–29，实际seed因专家失败跳号，落在200000附近；50候选/任务的完整panel上界为200064。

| 当前任务 | 原步骤段 | 换手段 | 换物体段 | 抓→推正对 |
|---|---:|---:|---:|---:|
| beat_block_hammer | 91 | 30 | 30 | 1 |
| blocks_ranking_size | 379 | 11 | 195 | 19 |
| click_alarmclock | 60 | 0 | 0 | 0 |
| click_bell | 89 | 29 | 0 | 0 |
| handover_block | 223 | 47 | 0 | 16 |
| move_can_pot | 107 | 0 | 0 | 17 |
| move_pillbottle_pad | 90 | 26 | 28 | 0 |
| move_stapler_pad | 92 | 15 | 30 | 2 |

真正保留换手 / 换物体正例的是6个任务；move_can_pot另有17对push；click_alarmclock在当前包只有原步骤。其余42个任务只有标准基础示范，详单在JSON的`only_standard_tasks`。已有字幕里的反事实文字不等于专家实际成功的反事实动作。

## 本批扩大范围（已冻结，尚未生成）

保留以上8任务，新增以下8任务；每个任务固定 **seed 2000000–2000049，共50个原始scene attempts**，合计800。失败不换seed、不以成功补足数量；保存原始失败原因、可行性与成功段。原240个场景和55对push保留。扩大后尝试过的私有场景240→1040（4.33倍），任务覆盖上限8→16。

| 新任务 | 原50回合里单独 `grasp_actor` 次数 | 支持依据 |
|---|---:|---|
| blocks_ranking_rgb | 76 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| handover_mic | 100 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| place_mouse_pad | 50 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| place_object_basket | 50 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| place_container_plate | 50 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| place_can_basket | 50 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| stack_blocks_two | 60 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |
| place_object_scale | 50 | 现有单primitive换手 / 抓取换物体接口兼容；新场景可行率待执行 |

备选任务：place_bread_basket、shake_bottle_horizontally、place_phone_stand。只有不可修复的接口问题才在新版manifest中替换，不因某任务成功率低而替换。双瓶、双鞋的同时双臂步骤不作为这批新任务。

**push 同步扩大：** 对 blocks_ranking_size、handover_block、move_can_pot 各50个已冻结的新场景，选择专家轨迹里最早的grasp→push候选，共至多150个候选。选择发生在push执行前，不失败后换成另一步。沿用已经验证的开夹爪接近、水平推0.08m和接触 / 位移语义校验。没有专家轨迹或没有该候选的场景保留为失败 / 无候选，不计正例。

**保持有效动作监督的份额：** 当前push两分支共8845帧，占CF的10.6824%。新训练两臂均固定CF内部motion-pair采样占比8845/82800（正、原分支一起）；总训练仍是75%标准 + 25% CF。物理新包只存真实数据，不复制RGB凑比例。新包每段有`is_motion_pair`，采样由新训练包装器处理。

沿用历史密度，800场景约对应24.7万新增arm/object/原步骤帧、约170GB未压缩RGB；这是容量估算，原样保留实际失败，**不承诺1500个正例**。原441个arm/object正段 / 240专家可行场景的密度推算约1470个新增正段，但新任务、原始seed的失败会降低此数。完整旧包RGB为57.23GB（53.3GiB）。

本批不新增press或release→close示范。release→close仍保留为未给CF示范的动作对。新增8任务此前均有标准示范，因此迁移面板必须称 **CF未见任务**，不能称“训练完全未见任务”。推荐留出的8个CF任务为：adjust_bottle, place_shoe, place_object_stand, stack_blocks_three, stack_bowls_two, shake_bottle, rotate_qrcode, move_playingcard_away。

## 可直接调度的入口

新manifest：`validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json`；任务清单：`train_tasks16.txt`。32份现有种子清单 / panel / variant / press metadata共959个不同数值seed与新seed区间交集为0；对比文件sha已保存在manifest。

1. `python3 training/scaleup_20261104/collect_cf.py --gpus 0,1 --execute`：每张指定GPU最多1个CF进程，调度固定16任务；复用原cf_expert，失败记录后继续剩余场景。默认不加`--execute`只打印CPU计划。
2. CF场景结束后：`python3 training/scaleup_20261104/push_pairs.py prepare`。它从固定150场景冻结最早push候选；新campaign私有train划分为episode0–49，旧motion split不改。
3. `python3 training/scaleup_20261104/push_pairs.py collect --gpus 0,1 --execute`，接着`... push_pairs.py validate`。
4. 用SIM Python执行`training/scaleup_20261104/pack_cf.py --execute`。只打包真正通过既有语义校验的正例；原始失败独立保留。最后才写最终包`DATA_READY.json`。

最终新包：`training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1`。基线与瓶颈只读这同一个包。

组ID特别处理：旧packer的group是task/episode/step，新panel同样episode编号会碰撞；合并时按source pack加命名空间，保留source_group，不把不同seed当兄弟动作。旧文件、旧数据包和正在运行的训练都不改。

当前状态：CPU清单与生成/打包入口已准备；本子任务**没有启动GPU、生成数据或训练**。父调度负责指定空卡后启动。
