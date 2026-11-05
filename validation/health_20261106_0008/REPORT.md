# 2026-11-06 00:08 北京：运行健康检查与两处修复

主线真实进程与进度正常：S在A100-2 GPU0–3，690/4000；C在H20-1 GPU4–7，3360/4000，参数/梯度/优化器/EMA与loss全部finite。A100-3八项hard三任务评测继续，A100-2 GPU4/6的bn42 E0为10/80、GPU7的E1为13/160。此处均为运行进度，不是最终科研结果。P已完成，不应计成“停止训练”。

发现并修复两处实际问题：

- 看板节点匹配只接受h20-*，漏列A100 hard和bn42；已匹配全部节点目录，新增a100-2回归样例，CPU检查PASS。刷新后两项训练和14项评测可见。没有为此重启GPU作业。
- 空/错指令8项在此前CPU队列恢复后，没有进入既有兼容namespace，导致checkpoint metadata或冻结场景JSON缺失；不是模型失败。新runner恢复legacy_namespace入口，并持物理共享GPU锁到原生作业退出。四模型checkpoint/场景CPU预检PASS。四项原指令80/80完成结果保留；8项失败原件归档，独立attempt重试。ctrl42空指令已实际服务连接并启动两个SIM，日志执行到282/400、283/400；尚未完成首场，未声称评测完成。hwloc打印拓扑warning后明确continue，服务正常，非致命错误。

扩大数据CPU打包仍运行。15:55Z→16:06Z实际read_bytes增加57,171,210,240，write_bytes增加33,219,674,112；因此不是仅有CPU心跳的挂起。DATA_READY尚未生成。扩大训练继续WAIT_USER_DECISION，官方初始化等待扩大训练，50任务评测等待新模型，均为计划等待而非故障。

原始健康快照为HEALTH.json；历史错误原件保留于H20共享eval/blind_prompt_20261105/runtime/namespace_failure_1793894529385057347及各原attempt。现有S/C、hard、bn42以及其他用户GPU均未被停止。
