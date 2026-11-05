# H20 小数据试验，2026-11-05

**14:15 后按用户要求接入 A100：P 显式分配 A100-3，C→ModA→S 保留 H20。** H20 共享 `runtime_h20/external_assignments/p.json` 只记录分配，不代表训练完成。四个 H20 CPU 队列均已重载并在领取 arm 锁后复查该分配，防止跨集群重复训练；外部 P 不请求 H20 四卡 gang。

A100 真实训练终态通过 `runtime_h20/external_results/p.json` 返回：`status` 为 COMPLETE/FAILED，`source_host=a100-3`，并携带同状态的完整 `source_terminal` 原件。该真实终态允许后续独立臂继续。P 的评测另等 checkpoint 按既有校验流程传到 H20 实体共享目录；`checkpoint_ready=true` 且原生 metadata 存在后才生成 EVAL_READY。未传完显示 WAIT_EXTERNAL_CHECKPOINT，不记成训练失败或评测0分。完成回执的字段合同和5项CPU检查见 `validation/live_status_20261105_0614/EXTERNAL_ASSIGNMENT_CPU.json`，四节点部署回执见同目录 `EXTERNAL_ASSIGNMENT_DEPLOYED.json`。

**当前用户最终安排：P → C → ModA → S；空/错指令评测在s43 E1后可开始。** 13:40 曾暂停 ModA 和第4层，之后用户明确恢复；历史暂停记录保留，`RESUMED_BY_USER_20261105.json` 为当前授权。额外 StarVLA/Qwen 下载已取消并按用户要求删除，不影响已有 π0/π0.5/X-VLA。

前三臂名字 `sep2x2_20261105_{plain,componly,seponly}_s42`，ModA 为 `moda_20261105_branchw_s42`，arm键为p/c/s/moda。三臂构成 plain、只压缩、只分离，已有bn42是分离+压缩第四格。ModA仅改变CF帧采样。

四臂各50步冒烟、1000 S1、4000 main，旧CF25%、batch64/FSDP4/seed42/EMA0.99；所有检查头损失标量为0。P/S不增加query参数、直接用CheckpointWeightLoader；C/ModA保留原32+32参数初始化。S的代码和CPU检查在`training/sep2x2_20261105`，S_READY前不会取卡。四节点共享arm锁，严格按P→C→ModA→S串联，失败保留并继续下一个独立臂。一个已准入臂在50/S1/main三段间保留同四张卡，避免插入其他作业；新臂重新检查时段。

评测只新增四臂共12项（每臂两次E0 dev、一次E1 160），引用已冻结H20-4 bnsdev FM42/bn42/bn43相同场景/噪声协议，不重跑六项基线；明确标注不同执行批次。全体终态后写`runtime_h20/eval/ALL_TERMINAL.json`，该记录保留，按13:55最新恢复决策，第4层已不依赖它，而只依赖s43 E1并避让四卡训练请求。

CPU配置、现有CF SHA、共享环境检查均已PASS，四个H20候卡进程已实际启动。H20-4等4张真实空卡；H20-1/2/3按22:00–08:00准入。小数据队列不依赖扩大实验DATA_READY。部署回执在`deployment_h20`，共享runtime路径保持不变。

下文为实施早期记录，不再作为派工清单。

本轮只运行 M2、ModA 两个 seed42 训练臂，替代已经退休的 A100 pilot 队列。

| 臂 | 主变化 | 正式名字 |
| --- | --- | --- |
| M2 | 原两组32 query合并为64个可见命令的query，一次VLM，保留原参数初始化 | m2_20261105_onepass64_s42 |
| ModA | 原瓶颈；CF样本中1/3从分岔窗口均匀抽样，其余2/3从所有非窗口帧抽样 | moda_20261105_branchw_s42 |

共同配方是 B0/30000 → S1 1000步 → 重置优化器 → main 4000步。batch64，FSDP4，EMA0.99，seed42，CF占25%，FM-only。S1保留原200步warmup、peak/decay均2.5e-5；main保留原9000步LR schedule，只运行前4000步。不是另开一条4000步衰减计划。

ModA逐一复现cmdchan的14维分岔判据：第一处最大关节差值超过0.02，W=clip(firstdiv,4,16)，窗口为段起点后的前W帧。当前旧CF包得到841段、4350窗口帧、78450其余帧；保留包括GAP在内的全部82800帧。100000次抽样窗口比例0.332、CF比例0.25103，见MODA_FRAME_PLAN.json。主抽样使用DataLoader种子派生的NumPy随机流；参考帧的精确随机访问仍保持原义。

每臂先50步冒烟，再S1/main。四个H20节点共享同一个arm锁，单个训练stage独占4张真实空闲卡，节点只按既有时段申请。H20-4全天；H20-1/2/3北京时间22:00–08:00新派工。已开始的stage自然结束；下一个stage重新走时段检查。没有占位进程。

实体输出根：`/data/yandong.wang/workspace/fore/h20_shared_20261104`。CF、base、datasetscache复用已有共享实体；B0/ctrl42及JAX环境从H20-4已有副本各复制一次并记录来源，没有重新跨机传输数百GB。

运行入口：`python3 -B h20_queue.py --supervise`，只允许H20。状态在共享根的`training/small_pilots_20261105/runtime_h20/nodes/<host>/CURRENT.json`，逐阶段指标在`arms/<arm>/jobs/<stage>/STEP.json`；所有失败保留。H204_GANG_REQUEST.json只请求低优先评测停止新占卡，让现有作业自然结束。

H20-4的`h20_eval.py`是有限CPU watcher：等瓶颈s43的E1终态，再注册两臂及FM42/瓶颈42同批参照，各E0两次和E1一次，共12项；checkpoint已共享，无额外中转。所有评测终态后写`runtime_h20/eval/ALL_TERMINAL.json`供第4层测试读取。检查头未训练，不用于候选排序。

旧A100 CURRENT和handoff STATE已经归档并标记MOVED_TO_H20；A100_RETIRED.json使旧监督入口直接退出。原冻结模型、训练器和评测文件均未修改。


## A100 P 自动返回 H20

`a100_handoff.py --arm p --supervise` 已启动有限CPU监督器，等 `runtime_a100/arms/p/OUTBOUND_EXTERNAL_RESULT.json`，不占GPU，也不影响训练开始。真实COMPLETE/FAILED终态先发送H20以解除后续独立臂等待；成功时再用原CRAFT的256MiB逐块SHA中转，保留断点和坏块隔离，传params、assets及原生checkpoint metadata。四次失败后留NEEDS_ATTENTION，不新登录。全部文件SHA验证并晋升H20规范共享路径后，才将checkpoint_ready设true；`h20_eval.py`负责原三项评测注册。

CPU端到端检查见A100_HANDOFF_CPU_CHECK.json；接收端部署、ping及CPU监督PID回执见 `validation/live_status_20261105_0614/A100_HANDOFF_*.json`。
