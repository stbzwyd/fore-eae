# hard8 空卡评测池（2026-11-05）

执行用户最新安排：S 优先于 ModA，C 与 S 可用不同四卡组并行；hard 不再等待空/错指令队列完成。

H20-1/2/3/4 各运行一个有限重试的 CPU supervisor，读取共享的 72 项冻结作业：8 任务 × FM42/bn42/bn43 × E1 rep0、E0 rep0/1。每个任务首次实际拿到空卡时绑定一台主机，该任务三个模型均在该机运行；不同任务可以分布到不同机器。按已批准时段准入，使用无 compute 进程且显存≤256MiB 的真空卡，并持有共享 GPU 锁；同机四卡齐备时优先让给小数据训练。

模型 rollout 使用已冻结的 hard 场景及 expert 缓存；专家可行性与 B0 标定保留原队列和输出，尚未完成不能写成全部通过。E0 可先产出原始 rollout，依赖可行性标签的统计等标签到齐再报告。

共享根目录：`/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/hard8_20261104_h20/elastic_20261105`。`MANIFEST.json` 固定作业；`groups/*/HOST.json` 记录主机绑定；`jobs/*/attempt*` 保留每次启动和退出；`nodes/*/CURRENT.json` 是各节点心跳；结果在 `results/`。CPU 重启不杀已启动的独立 GPU runner。

FM42 原来只在 H20-4 私有目录。本轮只搬该 checkpoint（12,440,172,726 字节、16 文件）到共享 `/data`，逐文件 SHA256 回读校验，收据在 `fm_copy/COMPLETE.json`。bn42/bn43 已在共享盘，复用真实文件。不会重拷训练数据集。

启动：`python3 -B hard_queue.py --supervise`（由各节点已有认证通道部署）。CPU 检查：`python3 -B check_cpu.py`。本目录不修改原模型、训练入口或冻结评测 worker。
