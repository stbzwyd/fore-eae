# s43 九项优先：最小接续

依据 `claude-s43-priority-h20-3-20261104`，只改变新 GPU 作业的分配。训练和已启动 GPU worker 不动；本次不部署 H20-3。

同步以下文件至 H20-4 的对应 E 镜像路径：

```
eval/craft_h20_20261101/s43_priority_20261104.py
eval/craft_h20_20261101/controller_s43_priority_20261104.py
eval/craft_h20_20261101/check_s43_priority_cpu_20261104.py
eval/craft_h20_20261101/S43_PRIORITY_CPU_20261104.json
validation/scaleup_20261104/early_eval_queue.py
validation/scaleup_20261104/check_early_eval_cpu.py
```

继续复用远端现有 `controller_r2.py`、`runner_r2.py`、所有 launcher/worker、REGISTRY 和 runtime。新 controller 在原 reconcile 接管并记录所有旧作业后，只把当前允许的新分配交给原调度循环；不改已冻结的 job 内容。原 register_eval watcher 无需修改，它看见新 controller/keeper 的同名锁后会接管已有调度器。

分配顺序固定：

1. 未登记满九项时，只等待 s43；不启动 AUX03 E1、unseen 场景或其它低优先作业。
2. 六项 E0 dev（3 模型 × 2 rep）全部达到终态后，才开始三项 E1。
3. 三项 E1 也全部达到终态后，才恢复其它作业和 early queue。
4. `FAILED` 是重试耗尽后的技术终态，不称为科学结果成功；失败照常保留。s43 训练真正 `FAILED/NEEDS_ATTENTION` 且没有活跃训练进程时，写明 `BYPASS_TRAINING_FAILED` 后放行独立工作；活跃训练或已完成控制臂会屏蔽旧失败记录。

控制器先后退出可能留下旧的 `COMPLETE` 状态；新 keeper 仅在同时取得既有 keeper/controller 锁后保存旧状态并重开 CPU 调度，不会误退出。它启动的新子进程始终是 `controller_s43_priority_20261104.py`。

接续步骤（由远程操作方核实 PID 后执行）：

- 记录旧 craft controller、其 keeper 和 early supervisor/controller 的 `/proc/PID/cmdline`、start ticks。
- 只向确认仍为这些 CPU 调度器的 PID 发送 SIGTERM，先停 keeper/supervisor，再停 controller；不用进程组 kill，不碰训练、durable runner 或 GPU worker。
- 同步上列文件，确认旧调度锁释放。
- 在 H20-4 已有 namespace 环境运行以下两个入口；E 仍指向源镜像，日志写真共享 `/data`。

```bash
PRIORITY=/data/yandong_claude_xfer/fore_eae/validation/s43_priority_20261104
EARLY=/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20
mkdir -p "$PRIORITY"
nohup /usr/bin/python3 -u -B "$E/eval/craft_h20_20261101/controller_s43_priority_20261104.py" \
  --supervise > "$PRIORITY/keeper_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
nohup /usr/bin/python3 -u -B "$E/validation/scaleup_20261104/early_eval_queue.py" \
  --supervise --root "$EARLY" --models "$EARLY/DEPLOY_MODELS.json" \
  > "$EARLY/priority_restart_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

观察 `PRIORITY/GATE.json`、`PRIORITY/events/` 和原 craft `runtime/state.json` 的 `s43_priority_gate`。当前 s43 仍训练时应为 `WAIT_S43_REGISTRATION`；early 的 `WAIT_PRIORITY.json` 应非空，新增 GPU jobs 为零。九项次序由 gate 固定，不再依赖原登记时优先级数组。全程仍保留双 GPU 锁、≤256 MB 且无 compute process 的占卡规则；只在 s43 可分配阶段取消原 controller 给其它队列的 90 秒优先等待。

CPU 检查：`/usr/bin/python3 -B "$E/eval/craft_h20_20261101/check_s43_priority_cpu_20261104.py"`。结果见 `S43_PRIORITY_CPU_20261104.json`，不调用 NVIDIA 或远端命令。
