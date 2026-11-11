# 当前任务表

实时文件：`E/task_runing.md`，其中 E 为 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae`。

表中只列当前实验、目的、进度和排队原因。完成的作业自动移出；不收录历史成功率。公开权重下载另列，不计作 GPU 实验。

2026-11-11 用户要求清除近期不需要的旧队列。`eval/queue_cleanup_20261111/RETIREMENTS.json` 记录已从实际派工清单退出的任务；看板过滤它们的旧等待快照，不再把取消项显示为“暂停待恢复”。已全部完成且没有待派工的队列不显示等待行。运行中的真实作业仍显示，历史结果及取消回执保留在总账/G4。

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
- H20-4 每轮一次 `fore-remote --purpose status` 只读查询；复用已认证连接，不重登。读取原评测调度、共享目录里的 early/hard 调度及 GPU 分配、公开权重下载状态，以及 H20 四卡小数据训练和第4层评测队列。
- 其余机器复用 `validation/gpu_pool_20261104/fleet/STATUS.json`，不额外建立 SSH 查询。CF 采集统计已返回的候选数量，非有效示范数量。
- A100 训练等待状态与模型下载状态直接读本地记录。

H20 小数据训练读取共享 `training/small_pilots_20261105/runtime_h20/nodes/h20-*/CURRENT.json`，补读对应 `arms/<arm>/jobs/<stage>/STEP.json` 和启动时间。只有节点自产的 `child_alive=true`、节点心跳与本轮查询均未过期时才记为运行；不通过 H20-4 的 `/proc` 判断另一台机器的进程。等待行分别标明 H20-4 全天派工，H20-1/2/3 北京22:00–08:00派工。旧 A100 小数据队列有 `A100_RETIRED.json` 或状态为 `MOVED_TO_H20` 就不再展示。

第4层的只读接口读取共享 `eval/blind_prompt_20261105/runtime/CURRENT.json`：ctrl42 是无CF微调对照，原/空/错指令各80场。最新 `claude-restore-l4-moda-20261105` 规定第4层只等s43整任务，优先hard，不等P/C/ModA/S评测；已就绪的四卡训练仍优先。此前暂停记录已归档。等待权重绑定不等于正在占卡；过期绑定/等待快照移入待确认，真正的 `PAUSED_*` 不展示为待开跑。

已取消或停止的额外模型下载不展示。A100保存的 `transfers/starvla_public_20261105/H20_CANCELLED_BY_USER.json` 优先于H20的旧快照，避免已停止的下载在下一次刷新时再次显示为 `DOWNLOADING`；不删除已有模型文件。

每行展示最近确认时间。来源超过 10 分钟或连接失败时，旧作业移入“待读取确认”，不把旧状态当作当前运行或空闲。结束时间只按已完成场景的均速估算；各任务复杂度不同，可能变化。

采集节点快照缺失或过期时，顶部保留已确认的GPU数，并列出采集状态待确认的机器；“未核实到采集”不能写成“采集已停止”。FM42 CFG screen2的旧队列遗漏启动单独标明，不能作为新主线或原定保留收尾任务展示。

本程序不派发、停止、重启 GPU 作业，不修改实验结果，不自动提交 Git。历史实验继续查看 `docs/RESULTS_LEDGER.md` 和 `docs/G4_PROGRESS.md`。Git 中的 `task_runing.md` 是提交时的快照，服务器上的同名文件持续刷新。


A100当前独立小数据入口读取`training/small_pilots_20261105/runtime_a100/nodes/*/CURRENT.json`，并核实本机真实子进程、阶段STEP/STARTED。它不受旧A100_RETIRED标记隐藏。四卡smoke与八卡正式阶段分别显示；step0表示初始化，不表示50步通过。H20的P外部分配等待不是训练完成。


专家可行性检查不再只显示`ALLOCATED`：读取实际`worker_<task>.json`、已完成场景文件和活跃durable runner，显示已完成场景数、当前场景/步骤。已完成且CPU请求owner死亡的残留请求不再列入当前看板，原请求文件保留。读取沿用每轮一次H20查询，不新增SSH循环、不修改GPU调度。

2026-11-05晚更新：S先于ModA，可和C使用不同空卡组并行。新增hard空卡池读取`validation/hard8_20261104_h20/elastic_20261105`；任务内三个模型同机，任务间可跨节点。各节点新鲜心跳和实际RUNNING作业才展示为运行，72项已登记但无GPU进程时只展示候卡。hard与第4层不再串行互等；GPU准入时段继续遵守。P先引用已有H20参照，不因机器不同自动重复评测。
