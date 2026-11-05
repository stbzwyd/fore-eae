# hard8 空卡评测池（2026-11-05）

执行用户最新安排：S 优先于 ModA，C 与 S 可用不同四卡组并行；hard 不再等待空/错指令队列完成。

H20-1/2/3/4 各运行一个有限重试的 CPU supervisor，读取共享的 72 项冻结作业：8 任务 × FM42/bn42/bn43 × E1 rep0、E0 rep0/1。每个任务首次实际拿到空卡时绑定一台主机，该任务三个模型均在该机运行；不同任务可以分布到不同机器。按已批准时段准入，使用无 compute 进程且显存≤256MiB 的真空卡，并持有共享 GPU 锁；同机四卡齐备时优先让给小数据训练。

模型 rollout 使用已冻结的 hard 场景及 expert 缓存；专家可行性与 B0 标定保留原队列和输出，尚未完成不能写成全部通过。E0 可先产出原始 rollout，依赖可行性标签的统计等标签到齐再报告。

共享根目录：`/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/hard8_20261104_h20/elastic_20261105`。`MANIFEST.json` 固定作业；`groups/*/HOST.json` 记录主机绑定；`jobs/*/attempt*` 保留每次启动和退出；`nodes/*/CURRENT.json` 是各节点心跳；结果在 `results/`。CPU 重启不杀已启动的独立 GPU runner。

FM42 原来只在 H20-4 私有目录。本轮只搬该 checkpoint（12,440,172,726 字节、16 文件）到共享 `/data`，逐文件 SHA256 回读校验，收据在 `fm_copy/COMPLETE.json`。bn42/bn43 已在共享盘，复用真实文件。不会重拷训练数据集。

启动：`python3 -B hard_queue.py --supervise`（由各节点已有认证通道部署）。CPU 检查：`python3 -B check_cpu.py`。本目录不修改原模型、训练入口或冻结评测 worker。

2026-11-05晚用户更新：先做beat_block_hammer、blocks_ranking_size、move_can_pot三个任务，每任务20场，B0与瓶颈s42各E1和E0 rep0，共12项。B0是原π0.5 RoboTwin标准数据微调30000步，用base配置；不是加过CF+push的FM42。瓶颈用check配置，动作执行25步和噪声协议保持不变。只对齐和比较完整方法，总体差异不能独立归因结构。

共享`THREE_TASK_PLAN.json`记录冻结任务与模型，`DISPATCH_FOCUS.json`限定允许新派发的名字。队列每轮重读清单与focus；未开始的旧八任务作业保留但不派，已开原生worker自然完成。focus完成后等研究决定再扩面。server wrapper显式复用已部署的openpi-client包路径；冻结OpenPI源码及模型参数不改。

23:20更新：H20没有空卡，三任务已整体分配A100-3，H20的focus.names置空避免重复。`a100_queue.py --supervise`复用相同有限队列，runtime在本项目`validation/hard3_20261105/a100_runtime`。冻结输入仅65文件/6.7MB包，整体及逐文件SHA验证，实体解压在`frozen_h20_inputs`；权重复用A100原件。实际batch单列A100，三任务全部两模型都在A100-3，不与H20混报。GPU真实空闲检查、共享锁、用户扩大训练hold继续；A100使用本机原Vulkan和标准数据资产路径。
