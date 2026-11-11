# IOQ 队列收尾（2026-11-11）

用户要求撤销近期不需要的等待项。两个从未STARTED的old_dev_r0/r1已在各job锁内核对后取消，原51项MANIFEST完整归档，active清单保留48项added8与1项core160。正在运行的评测自然完成，未停止GPU进程、未重载现有评测控制器。

held8条件扩面以final_20261110/RETIREMENT.json持久关闭，source queue key为ioq_final_held8_20261110（统一清单别名ioq_held8）。原8个锁定模板保留；自动门槛原会生成8任务×2噪声共16项，当前从未生成FINAL_MANIFEST。没有用NO_ADVANCE替代用户取消，没有写科研判负。

纯CPU门槛监督器4081313及子进程4081345经UID、命令、startticks核对后顺序SIGTERM，均已退出。未来监督器入口、gate.once、held8生成和校验均读取退休回执，不会恢复扩面。4项轻量CPU检查通过；A100-1/2实时控制器已热读49项，两个取消ID已消失。既有controller不重载，当前任务不受影响；源代码同时支持后续启动的controller在全部收尾后退出。

证据：CANCELLATION.json、CPU_GATE_STOP.json、CPU_ACCEPTANCE.json。历史MANIFEST和所有已有评测结果保留。此变更只触及IOQ路径，不修改共享调度策略、训练、G4或结果总账。
