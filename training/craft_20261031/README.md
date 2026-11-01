# CRAFT 实现与运行入口

依据 `docs/SPEC_CRAFT_STEP_SKILL_20261031.md` 和 G4_PROGRESS 中
`claude-craft-release-20261031`、`claude-craft-nudge-20261101-0935` 执行。

2026-11-01：8 项 CPU 合同通过，实际 3B 构造及 B0 装载通过。
这只证明实现合同；当前还没有 CRAFT 行为评测结论。

## 实现

- `../loss_variants/craft_model_20261031.py`：32 个技能 query、32 个状态 query，
  动作专家仅访问两组 query 的 KV。状态前缀包含图像及本体状态，不含任务文字。
- 前缀和 query 采用缓存分块计算，实现规定的单向依赖。首次拼接实现的
  严格前缀一致性检查失败（0.5），失败原件保留；缓存实现的差异为 0。
- 技能对比更新技能通路及动作专家；改变/保持项冻结动作专家、状态表示，
  只让梯度经技能 KV 回传。每个 batch 最多使用 16 个有效锚点。
- `../loss_variants/craft_data_20261031.py` 在原 StepCheckDataset 输出上追加字段。
  原始 frame index 建立完整映射，参考动作以参考自己的状态做 delta 与归一化。
  同标签正例来自不同 episode。`release>close` 不进入负例和改变项。
- 独立 Observation 子类与仅在 CRAFT 进程安装的适配器；没有编辑旧 Observation、
  pi0.py、train.py 或四个共享评测入口。
- `../../eval/craft_serve_20261031.py` 同时覆盖普通推理和 E0 候选采样。
  CRAFT 不训练旧检查头，`op=score` 明确不支持；使用 first-candidate 评测。

## 验收记录

`CPU_ACCEPTANCE.json` 是启动门槛，绑定源码 SHA；不是人工填写的行为通过结论。

| 合同 | 实测 |
|---|---|
| 前缀、状态隔离、瓶颈 | 不应变化的位置 max_abs_diff = 0 |
| 梯度 | L_skill→状态query = 0；L_cf→动作专家 = 0、→技能query非零；FM→两组query非零 |
| 数据 | 2000条，724个有效锚点（36.2%），正例不同episode 724/724 |
| 变换 | 原锚点字段逐位一致，参考50×32、末18维全零 |
| 留出 | release→close 使用0次；池中488条该类反事实被排除 |
| 旧服务 | 实际FM checkpoint CPU动作50×14，前后差异0；三种旧配置pytree不变 |
| 新采样 | 真实小Gemma CPU确定性采样及候选API一致；实际3B另做构造/装载检查 |

1627段CF来源seed已核实；1537段可解析标签，90段未解析，只排除参考池，
不删减FM训练数据。`CPU_DATA_attempt1.json` 保存按动作对的精确/手+动词/无参考计数。
`CPU_MODEL_attempt1.json`、`cpu_structure_attempt1.log` 保留初次实现失败。

## 运行

Python：`workspace/shared/envs/openpi-fore-v2/bin/python`。源码为本实验的
`code/pi05`，不是 benchmarks 下另一份 OpenPI。

```bash
python -B training/craft_20261031/launch.py --mode inspect --stage s1
python3 -B training/craft_20261031/craft_queue.py --supervise
```

队列仅允许 A100-3。确认 GPU 共用锁和无 compute PID 后：单卡 batch8/20步，
8卡 batch64/50步，S1 1000步，S2 9000步，瓶颈FM对照9000步。
只有8卡冒烟OOM可将K从16减为8，batch64不变。
初始化和数据配比为已批准配方；S2与对照均从同一S1参数开始。

`runtime/CURRENT.json`、`runtime/SUPERVISOR.json` 是实时状态。
独立 runner 保存训练退出码；控制器重启会等待并接管原runner，不重复启动训练。
非有限loss停止本队列所属训练PID，失败保留并停止后续训练。
训练结束才解除本队列持有的评测 drain；没有杀原评测。

S2保存4000、9000步，事件写入 `runtime/eval_requests/`。事件本身不代表
已中转或已评测；必须结合远端接收与评测回执确认。
变体 r4 文件独立于仍在运行的 r3，当前锁定为 PENDING_DEV_SELECTION。
dev选定checkpoint后再开放test，不能用test选择checkpoint。

本轮测试日志和检查报告进入版本控制；大型checkpoint、训练数据和仿真结果仍在实验存储。
