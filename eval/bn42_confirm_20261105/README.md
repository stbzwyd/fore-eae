# bn42 标准补测（2026-11-05）

用户重新授权在任意空闲 A100 上补测一轮 E0 和 E1，结束后看结果再决定第二轮 E0。当前分配 A100-2：GPU4/6 跑 E0 rep0（80 个固定专家场景，每卡1个SIM），GPU7 跑 E1 rep0（160 个 screen2 场景，同卡2个SIM）。S训练0–3、外来GPU5及A100-3 hard不动。

这两项是标准 clean 设置，不装 hard runtime。checkpoint、场景、专家缓存和逐场逐call噪声沿用P比较协议，实际评测主机与执行批次单列。旧取消记录与部分结果保留，新补测使用独立名字和目录。

计划：`validation/bn42_confirm_20261105/PLAN.json`；原生输出：`runtime/results/`；节点心跳：`runtime/nodes/a100-2/CURRENT.json`；第二轮未注册标记：`SECOND_E0_DEFERRED.json`。

入口：`python3 -B eval/bn42_confirm_20261105/controller.py --supervise`。同一有限队列持有实际GPU锁、复查NVML占用，并继承GPU锁给独立runner。只登记两项，不会自动生成rep1。
