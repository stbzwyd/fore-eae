# P就地评测：最新安排

用户明确先复用H20与A100已有结果，不为机器不同重跑s42；差异大、影响判断时再复测。探索先看结果，所有输出标明机器与批次。2026-11-05 19:29该决定覆盖本目录早期补测计划。

P在A100-3本地：E0 odd80 rep0用GPU0/6、rep1用GPU1/7；E1 screen2 160场用GPU2/3/4/5。单场技术检查已通过。噪声按scene/episode/step/call确定，不依赖GPU或shard编号。E1分片扩大前停止原单卡launcher，原3场结果保留，新launcher同out/spec继续，另存BATCH_GPU_REALLOCATION，不重复已完成场景。

A100瓶颈s42三个补测已CANCELLED，停止时E0两轮各4场、E1 10场，原件保留于runtime/jobs与E/eval/results/a100pilot_20261105_bn42_*。引用H20现成结果，暂不新增复测。旧FM两个重复服务早已REUSED_EXISTING，引用旧A100 E0 odd子集及screen2 E1，见REFERENCE_REUSE.json。MANIFEST保留原作业声明与取消终态对应，控制器优先尊重终态，不自动复活。

入口：python3 eval/pilots_a100_20261105/controller.py --supervise。CPU监督采用durable runner、独占锁与有限重试，当前状态runtime/CURRENT.json；每5分钟看板读取。原step_eval/eae_launch/eae_run/pi0/train文件未改。
