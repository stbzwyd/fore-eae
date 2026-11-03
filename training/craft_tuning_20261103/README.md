# 已批准 CRAFT 续跑：control4000 → AUX03

2026-11-03 14:06 北京部署，依据 `claude-aux03-approved-20261103`。这是既有授权调参队列，未实现/启动新的内部旁路或BAS式臂。

- 当前full9000继续：trainer3856251、runner3856248保持不变，冻结46份来源SHA未变。仅按UID/PID/start_ticks/argv退休旧监管3791734/3953416，替换为 supervisor465147 / controller465159。
- 新监管仍用 `training/craft_20261102_gpu_recovery/runtime/`，已实际收养full，核验时step8378、finite。full完成后自动接control，再接AUX03。
- control用原名`craft_20261101_obj14_fmonly_s42`、原S1/1000起点；只把停止步数设为4000，**保留原9000步cosine学习率日程**，因此与full前4000步日程匹配。没有把LR也改成4000步衰减。
- AUX03名`craft_20261102_obj14_aux03_s42`，S1/1000起点，9000步，β=.009、γ=.3；其余模型/数据/seed42/batch64/LR/EMA不变，复用已通过的8GPU叶检查和分段梯度实现。
- `CONFIG_ACCEPTANCE.json`为CPU配置检查；没有重复GPU冒烟，当前训练不受干扰。只清理本目录此次新生成的可再生pyc，正式进程用-B及PYTHONDONTWRITEBYTECODE。

## H20接续

独立扩展 `transfers/craft_tuning_20261103/handoff.py` 已部署到H20对应绝对路径。复用原256MiB+两端SHA、坏块保留、150GiB空间预留及已有SSH通道。旧源端supervisor3393640/watch221774在WAIT_CHECKPOINT时按身份退休；原状态另存，旧STATE/SUPERVISOR写明DELEGATED_TO_TUNING。新supervisor464747/watch464749心跳正常。

新源端状态改读：`transfers/craft_tuning_20261103/STATE.json`。outbox仍为`training/craft_20261101_objective_fix/runtime/eval_requests/`。

监听full4000(已完成并继承receipt)、full9000、control4000、aux03_4000、aux03_9000。每份只传一次，现有FM基线不重跑。新checkpoint先只注册E0 dev rep0/rep1；两者终态后追加screen2 E1，确保顺序。若一项E0技术失败也保留并允许独立E1接续，不因它永久卡住。已有full4000的三项和H20 controller/keeper均未重启。

`transfers/craft_tuning_20261103/CPU_ACCEPTANCE.json`是纯文件注册模拟，覆盖checkpoint身份、幂等、baseline不变和E1延后。`H20_DEPLOY.json`有远端源码SHA回读，`DEPLOYMENT_VERIFIED.json`有实际进程/心跳。

当前只是链路就绪与full继续，不是control/AUX03已开训，也不是它们已有评测结果。
