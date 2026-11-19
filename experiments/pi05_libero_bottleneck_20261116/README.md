# π0.5 LIBERO 双路：从官方 base 开始

用户2026-11-16批准。只新增双路训练；官方pi05_libero成品用作基线，不重训普通。

- 初始化：../20261019_pi05_control_confirmation/assets/pi05_base_official_jax/params（已存在）。
- 官方基线：../../../checkpoints/pi05_libero_official（实际绝对路径见PLAN.json，已存在）。
- 数据：physical-intelligence/libero；DATA_SOURCE.json冻结revision。40任务、1693示范、273465帧，约34.94GB。旧130任务HDF5包不冒充官方同配方数据。
- 配方：batch256、30000更新、AdamW、10000步warmup至5e-5后恒定、EMA .999、seed42、action_horizon10；无CF或辅助损失。
- 双路：32含指令query + 32无指令query；只读两组query的KV。沿官方discrete_state_input=False，π0.5动作suffix无独立状态token。这里无指令分支为图像分支，不额外加入状态输入。
- prepare_data.py：仅CPU/网络下载，现有权重不重下。
- launch.py：新文件适配现有双路实现，不改冻结pi0.py/train.py；独立配置、checkpoint与日志。
- finite_chain.py：数据就绪后检查配置，取得A100-3八张真空卡互斥锁，先50步smoke，再从base重新开始正式30K。smoke更新不用于正式模型，不增加正式模型训练步数。GPU失败终止此链，保留日志，不盲目重启。
- STATUS.json为当前状态；STEP.json为最近训练记录；CONFIG_CHECK.json为配置检查；各阶段EXIT独立保留。
- 看板：../20261020_eae/task_runing.md，5分钟刷新。

环境：/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python。数据准备未完成前不占GPU。Plus仅评测，不使用Plus训练数据。

## 标准 LIBERO 评测，40 任务 × 10 场

A100-3 的 CPU 等待程序在训练成功退出、最终权重写完且 GPU 释放后启动评测。先测双路的 30000 步 checkpoint。双路 400 场完成后生成[结果与公开分数对照表](eval40x10/RESULTS.md)，再测官方已在 LIBERO 上微调的 π0.5，官方 400 场完成后更新同场景对照。两模型都跑 Spatial、Object、Goal 和 Long（libero_10），每套 10 个任务，每任务使用官方前 10 个初态。逐场配对初态和采样噪声，按官方示例每 5 个动作重规划。每个模型 400 场。

训练进度看 STEP.json。两模型已完成数、成功数和派工状态见 [评测回执](eval40x10/STATUS.json)，场景与初态摘要见 [冻结面板](eval40x10/scenes.json)。

## LIBERO-Plus 零样本评测

本批在 A100-3 使用同两份权重，先双路 30000 步，再官方 `pi05_libero`。两模型各评四套共 10030 个扰动变体，每个变体取发布版的第一个初态，使用相同采样噪声，每执行 5 个动作重新调用策略。两份权重均只在标准 LIBERO 上微调。

两边使用本地固定版本 Plus 的 `task.language` 原文。部分非语言扰动的指令含有生成变体时留下的文件名后缀，每场实际采用的指令保存在冻结面板。各扰动类型的成功率独立报告，总成功率按全部变体计算。[发布版指令说明](https://github.com/sylvestf/LIBERO-plus/issues/65)

派工进度与本轮模型见 [Plus 运行回执](eval_plus/STATUS.json)。每个变体单独保存，两模型完整结果按相同初态配对。[Plus 分项成绩](eval_plus/RESULTS.md)
