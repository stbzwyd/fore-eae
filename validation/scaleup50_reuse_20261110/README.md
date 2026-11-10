# 50任务整任务评测：复用历史B0面板

此次只评测已完成的16任务CF扩大 plain 与扩大瓶颈。两个模型各50任务、每任务20场，共2000次新rollout。历史B0的709/1000直接引用，失败与成功都保留。B0是官方π0.5在标准RoboTwin 50×50示范上训练到30000目录的EMA，非零样本官方base。

复用历史`checkpoint030000_all50/official_eval_contract.json`中的全部场景、episode编号、文本和噪声。执行协议为预测50、执行50、去噪10；每次噪声为`SeedSequence([42, scene_seed, original_episode_index, call])`。这与当前execute25主表分开，属于历史面板复用，不称新鲜测试，也不与旧50×100基线重复计数。

新worker来自旧`run_official.py`：仅调整模型身份、输出目录与单任务分片。取图、原生14维状态、旧`Adapter(policy.infer)`、50动作逐条执行、物理trace和视频循环保留。两个新模型使用各自checkpoint的规范化，CPU核对其SHA与旧B0完全相同。旧来源和所有旧结果未修改。

独立`MANIFEST.json`登记100项；每个任务的两个模型固定到同一A100，50个任务轮流分配给A100-1/2/3。历史B0原记录没有逐场hostname，本轮明确标记历史批次，允许探索复用，不冒充三模型同机新测。

优先级8.5，位于现有主线、R1、held160、s43、IOQ之后，selectivity之前。真实空卡才分配；运行中任务不打断。每个模型先运行`adjust_bottle`原20场任务，其episode000生成有效complete结果后，自动放行余下49任务。任务成功或失败都可通过这项执行检查，不根据成功率筛选。

复用durable task/GPU锁。已完成场景不重跑；技术中断的部分产物归档到该场`attempts/`。环境类故障至多自动重试三次，其余失败保留后继续下一项。

入口：`eval/scaleup50_reuse_20261110/controller.py --supervise`。看板读取`nodes/a100-*/CURRENT.json`，每任务进度/结果为`results/<model>/<task>/summary.json`，每场完整视频和动作记录在其`episodes/`。`DEPLOYED.json`记录CPU守护实际启动/候卡状态，CPU通过不代表GPU评测已经完成。
