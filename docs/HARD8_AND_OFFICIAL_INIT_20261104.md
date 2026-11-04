# Hard 8任务评测与官方初始化后续训练

用户在2026-11-04明确确认：`harn`指RoboTwin hard／随机化环境；`官方pi0`指官方预训练π0.5。两项已授权，不替换当前AUX03、s43或扩大实验。

## 1. Hard：检验随机化场景下的跟随与执行保持

- 使用本地官方`demo_randomized.yml`，同时包含背景、光照、桌高、干扰物随机化；标准整任务使用配置指定的`unseen`指令。E0仍用该场景专家轨迹产生的步骤字幕，两种指令来源分别记录。
- 原dev8：beat_block_hammer、blocks_ranking_size、click_alarmclock、click_bell、handover_block、move_can_pot、move_pillbottle_pad、move_stapler_pad。
- 每任务从固定新候选seed中取前20个专家可行场景，共160场。候选范围620000000..620700999，与扩大训练和clean扩大评测分开。
- 主比较为FM42与瓶颈42，同机同批同场景。E0两个推理噪声重复，各160场；E1每模型160场。两个噪声重复不计作两个训练seed。
- 重建hard专家缓存与B0校准、换手/换物体专家可行性。不能把clean的expert.pkl或校准直接拿来当hard结果。
- 报换手、换物体、抓→推、其余逐动词、原步骤、整任务；保留失败、缺失、不支持的条件和支撑数。现有判据不随结果调整。
- 这是同任务随机化条件下的鲁棒性测试；与未给CF示范的任务迁移分开报告，不能把两种泛化混在一起。
- H20-4先完成s43九项。之后旧模型16任务CF-unseen优先取得其两张并发卡；它已有两个活跃GPU作业时，hard8可用额外空卡并行，最多两张；旧队列结束也可继续。每次新派发重新检查，不以CPU等待状态冒充正在用卡，不与他人进程共卡。H20新结果与缓存落在`/data/yandong_claude_xfer/fore_eae/validation/hard8_20261104_h20/`。
- 新入口位于`eval/hard8_20261104/`，原step_eval.py、eae_run.py、eae_launch.py保持不变。

## 2. 官方初始化：从RoboTwin适配第一步就带瓶颈

- 只新增一个训练臂：`officialinit_20261104_bottleneck_s42`。不为补齐消融再新增一个官方FM臂。
- 初始权重：`20261019_pi05_control_confirmation/assets/pi05_base_official_jax/params`，来源为官方`gs://openpi-assets/checkpoints/pi05_base/params`。
- 32技能+32状态query从官方文字embedding均值加小噪声初始化；不复用B0的query均值。其余主体权重继承官方π0.5，整个模型联合微调，并非随机从零预训练。
- 复用本轮扩大CF包与标准数据，75%标准/25%CF，s42，batch64，1000+9000步，纯FM；LR、EMA、阶段优化器重置与本轮B0-init瓶颈一致。
- 对照是本轮`scaleup_20261104_bottleneck_s42`。它回答初始化路线的实用差异，不用于单独证明瓶颈结构贡献；B0额外有30000步RoboTwin训练历史，后续预算相同不等于总训练计算相同。
- 后续队列先等本轮扩大训练和评测链结束，再等A100-3八张卡真正空闲；50步技术试跑后接1000+9000步。训练失败保留原因和产物，依赖阶段不伪装完成。
- 新文件在`training/official_init_20261104/`。完成后发出独立`EVAL_READY.json`，须与B0-init瓶颈在同机同批评测；训练完成不写成行为验证完成。

研究问题继续固定为：给定正确细粒度命令，能否正确改变行为并保留原有执行能力。这两项分别检查环境变化和初始化路线，不新增方法方向。
