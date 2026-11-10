# 离线 selectivity 队列

五个已有模型：P9000、bn9000、扩大 plain、扩大瓶颈、ctrl42。每个模型单独运行一次离线推理；不训练、不启动仿真。所有模型使用同一份 320 帧面板与噪声，比较真实执行的 14 维动作变化。

输入是已有 core 专家观测缓存的步骤边界代理与步骤中段，每任务各 20 帧。hammer 使用训练专家缓存并明确标注；这不是 held8，也不是真实反事实分岔点。结果只能说明响应幅度，不能代替跟随方向或任务成功率。

`MANIFEST.json` 为独立五项清单。A100-1/2/3 各有 CPU 守护，复用现有全局任务锁、GPU 锁与真空卡检查；每台最多运行一个此类探针。优先级为主线所有就绪作业之后（rank 9），完整 50 任务之前（rank 10）。运行中的作业不被中断。H20 不派发。

每次尝试写入 `results/<role>/attemptN/`，保留失败及旧结果。环境错误至多重试三次；其它错误终止该项，后续项目继续。仅 `RESULT.json` 的状态、模型、checkpoint、面板 SHA 全匹配，才生成 `summary.json` 的完成标记；其中保留 `CORE_PROXY_ONLY` 限定。

看板读取 `nodes/a100-{1,2,3}/CURRENT.json`；状态为运行时可进一步读 `results/<role>/attemptN/PROGRESS.json`，展示 `done/total`。任务终态在 `jobs/<name>/TERMINAL.json`。没有 GPU 作业时，CPU 守护仍会继续候卡。

入口为 `eval/selectivity_20261110/controller.py --supervise`；`start_queue.py` 只启动缺失的 CPU 守护。`QUEUE_CPU_CHECK.json` 是代码与排队检查，不代表 GPU 推理完成；`QUEUE_DEPLOYED.json` 单独记录实际运行状态。
