# A100 小数据训练入口

这些模型可以在 A100 上训练。此前 H20 限制来自部署与排队安排；A100 已有同一份旧 CF、基础 LeRobot、B0 和 Python 环境，无需再传数据。

当前只把 P 固定分配给 A100-3。`A100_ASSIGNMENT.json` 要求 `remote_pause_verified=true`，对应 H20 四节点已经跳过 P、等待外部训练结果，避免双重训练同一个名字。P 的正式名字仍为 `sep2x2_20261105_plain_s42`，保留与现有 H20 评测服务兼容的接口。

本次开始于北京时间 2026-11-05 14:22:29：GPU0–3 做50步冒烟，之后等待全8卡做 S1 1000步、重置优化器、主段4000步。batch64、seed42、CF25%、EMA0.99、FM-only、检查头损失0，主段仍使用9000步学习率日程的前4000步。只改变GPU分片数；正式训练与原bn42一样用A100八卡。每段新开始之前，扩大数据若已就绪则扩大训练先行；已经开始的训练段自然完成。原GPU6的E4评测未停止。

四卡冒烟若因OOM失败，原失败保留在 `jobs/smoke50`，只允许一次新的八卡50步回退，输出 `jobs/smoke50_fsdp8_retry`；其它技术失败保留后停止该臂。不会跳过真实损失/显存故障直接长训。

CPU supervisor入口：

```sh
python3 -B training/small_pilots_20261105/a100_queue.py --supervise --arms p --smoke-gpus 0,1,2,3 --gpus 0,1,2,3,4,5,6,7
```

`--run` 或 `--supervise` 才会执行；不带执行开关只打印计划。实际取卡在统一host GPU锁与旧A100-3训练锁均成功之后，重新核对计算进程、显存和使用时段；不与外来进程共卡。

当前runtime：`training/small_pilots_20261105/runtime_a100/`。

- 节点心跳：`nodes/a100-3/CURRENT.json`，含arm/stage/gpus/child_alive/step/step_file。
- 原始逐段记录：`arms/p/jobs/<stage>/STARTED.json`、`STEP.json`、`TERMINAL.json`、`ACCEPTANCE.json`。
- 整臂真终态：`arms/p/TERMINAL.json`。
- 发H20的小receipt：`arms/p/OUTBOUND_EXTERNAL_RESULT.json`；只有真实COMPLETE/FAILED才释放H20后续依赖。
- 成功后的checkpoint请求：`eval_requests/p.json`，权重仍需按既有校验中转完成。训练完成不等于H20权重已传完或行为评测已完成。

`a100_handoff.py`由H20接入代理维护，队列在终态时以独占锁确保其有限handoff。现有认证连接中断不重新登录、不要求密码/OTP。原冻结模型、训练器和四个评测入口未改。

CPU检查见 `A100_CPU_CHECK.json`。真实CPU inspect包括4卡S1与8卡主段；未做GPU数值冒烟前不能称GPU检查通过。预估正式八卡FM为约2.7–3.2秒/步，5000步约3.8–4.5小时，另有数据初始化与编译；最终以烟测和正式训练实测为准。
