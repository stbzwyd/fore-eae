# CRAFT obj14 的 checkpoint 中转与 H20 dev 接续

2026-11-01 19:53 北京：已部署，实际状态 `WAIT_CHECKPOINT`。这表示链路就绪，没有新的权重传输或方法评测已经完成。

- A100 新 supervisor PID3393640，watch PID3393651；20秒心跳，20分钟陈旧重启，最多3次恢复，72小时有限运行。
- 只监听 `training/craft_20261101_objective_fix/runtime/eval_requests/`。
- 三项独立身份：`obj14_full_4000`、`obj14_full_9000`、`obj14_control_9000`。拒绝旧实验名/旧事件身份。
- 复用未改动的 `transfers/craft_20261101/handoff.py` 的256MiB分块、两端SHA、坏字节隔离、150GiB空间预留和已认证SSH机制，运行前核对source SHA。
- H20 接收脚本部署在本目录的同一绝对路径。现有 H20 CRAFT controller248987 / keeper197866保持运行，不额外启动一个竞争调度器。
- 校验完整checkpoint后才向原冻结 `h20_craft_dev_20261101` registry追加每模型3项：E0奇数dev场景rep0/rep1和E1 screen2。独立方法名带obj14；三项现有FM基线逐位保留，不重复启动。没有test作业。
- 旧A100 transfer supervisor2861242/watch2861245在确认为空闲WAIT_CHECKPOINT后，按UID、argv、PID/start_ticks精确退休；前后证据保留在`OLD_WATCHER_BEFORE.json`和`OLD_WATCHER_RETIRED.json`。未触碰旧训练队列或GPU7评测。

CPU验收 `CPU_ACCEPTANCE.json` 共13项PASS，包括事件路径/实验身份、拒绝坏字节并保留、SHA promotion、幂等、三checkpoint到九项dev、基线保持和sealed时机。小fixture不是真实模型传输或评测结果。

部署证据：`DEPLOYMENT_FINAL.json`、`SOURCE_TO_RECEIVER_PING.json`、`H20_READY_FINAL.json`。
源端watcher与H20 controller实际心跳均已核验。H20 registry此时仍是3项已完成FM基线，新增模型作业为0，等待真实checkpoint。
