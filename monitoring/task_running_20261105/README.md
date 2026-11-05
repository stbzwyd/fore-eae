# 当前任务表

实时文件：`E/task_runing.md`，其中 E 为 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae`。

表中只列当前实验、目的、进度和排队原因。完成的作业自动移出；不收录历史成功率。公开权重下载另列，不计作 GPU 实验。

`dashboard.py --supervise` 已作为独立 CPU 进程运行，每 300 秒启动一次只读采集，并原子更新 Markdown。单次采集异常会保留上一版，监督进程继续下一轮。PID 和启动时间见 `runtime/STARTED.json`；最近一次成功刷新见 `runtime/REFRESH.json`；监督状态见 `runtime/SUPERVISOR.json`。不要重复启动监督进程，独占锁会拒绝重复实例。

从 E 目录手动刷新一次：

```sh
python3 -B monitoring/task_running_20261105/dashboard.py --once
```

CPU 检查：

```sh
python3 -B monitoring/task_running_20261105/check_cpu.py
```

数据来源：

- A100-3 原评测调度状态、实际作业描述和当前 summary；检查 PID 与进程启动时刻。
- H20-4 每轮一次 `fore-remote --purpose status` 只读查询；复用已认证连接，不重登。读取原评测调度、共享目录里的 early/hard 调度及 GPU 分配、公开权重下载状态。
- 其余机器复用 `validation/gpu_pool_20261104/fleet/STATUS.json`，不额外建立 SSH 查询。CF 采集统计已返回的候选数量，非有效示范数量。
- A100 训练等待状态与模型下载状态直接读本地记录。

每行展示最近确认时间。来源超过 10 分钟或连接失败时，旧作业移入“待读取确认”，不把旧状态当作当前运行或空闲。结束时间只按已完成场景的均速估算；各任务复杂度不同，可能变化。

采集节点快照缺失或过期时，顶部保留已确认的GPU数，并列出采集状态待确认的机器；“未核实到采集”不能写成“采集已停止”。FM42 CFG screen2的旧队列遗漏启动单独标明，不能作为新主线或原定保留收尾任务展示。

本程序不派发、停止、重启 GPU 作业，不修改实验结果，不自动提交 Git。历史实验继续查看 `docs/RESULTS_LEDGER.md` 和 `docs/G4_PROGRESS.md`。Git 中的 `task_runing.md` 是提交时的快照，服务器上的同名文件持续刷新。
