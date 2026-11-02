# CRAFT 恢复前 H20 与中转只读核验

实际核验时间：2026-11-02T01:25:04.822222+00:00（北京时间 UTC+8）。全部使用已认证共享管道，没有重新登录、没有修改训练/评测/中转源码或进程。

## 实测状态

- H20-3、H20-4 各8卡无compute PID，H20卡实测143771MiB。
- H20-4 CRAFT controller248987、keeper197866均存活，身份与脚本匹配，心跳2026-11-02T01:23:46.059939+00:00，WAIT_NEXT_CHECKPOINT。
- 冻结dev批次仍有原3项FM基线，全部COMPLETE；received为空，无新CRAFT行为结果。
- A100 transfer supervisor3393640、watch3393651存活且新鲜WAIT_CHECKPOINT；源码3项SHA核对通过。
- receiver实际RPC ping通过，返回可用空间4312612667392字节（约3.92TiB），超过150GiB保留线；receiver3项源码SHA一致。
- 当前链路无需重连、重启或重部署。

## 新8卡队列接续要求

旧转运器固定监听：`training/craft_20261101_objective_fix/runtime/eval_requests/`。
继续写full_4000/full_9000/control_9000，revision必须`obj14_tmask_20261101`，实验身份仍是obj14同名。新GPU恢复runner的日志/runtime可独立，但不能悄悄更换outbox或权重名字。每checkpoint经全文件SHA/分块SHA验收后，追加E0奇数dev rep0/rep1及E1 screen2，共3项；现有FM基线不重派，不触碰test。

## 昨夜13小时停止的实际机制

原G4_PROGRESS在11-01 20:23确实已有FAILED和异常traceback，并非完全没写停止记录。但正文没有明确的`NEEDS_ATTENTION`标签和非有限叶子路径。原CURRENT为NEEDS_ATTENTION，supervisor为STOPPED_NEEDS_ATTENTION，这是数值失败后的预定终止，不属于进程意外死亡。因此看门狗不会也不应该无限重开同一条NaN训练；它本身不具备自主分析/修改目标或优化器的能力。

建议root在新queue执行：每个确定失败/NaN都追加一条明确`NEEDS_ATTENTION`到G4，带实验名、实际step、第一坏叶子及报告路径；停止后更新supervisor状态。运行中20分钟心跳陈旧按有界恢复处理；确定数值故障保存现场并停止，不能把它当环境故障重试。当前用户已经给出恢复规则，因此这次能直接按规则走8卡。

## 命名空间注意事项

第一次host普通fore-remote查询的JSON也保留：GPU结果正确，但实验目录不存在，不能据此判定结果丢失。controller在a100ns挂载命名空间；正式核验使用已有`/home/yandong.wang/a100ns.sh`，与实际transfer receiver调用完全相同。H20 namespace JSON和receiver ping才是实验链路的验收来源。

证据见同目录SUMMARY.json、H20 namespace快照、A100快照及RECEIVER_PING。这里只证明当前链路可用，未把ping或WAIT_CHECKPOINT当作真实权重传输完成。
