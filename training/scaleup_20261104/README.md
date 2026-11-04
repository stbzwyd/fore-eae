# 扩大训练：纯 FM 对照与 32+32 瓶颈

2026-11-04 用户批准“训练和评测都扩大”。这批固定比较一个因素：动作专家读取完整前缀，还是只读取既有 32 skill + 32 state query。两边都只优化普通 32D flow-matching；不加 CRAFT 辅助目标，不复用历史含 check 损失的 FM 权重作为新对照。现有 s43 不重启、不改动。

## 配方

| 项 | 纯 FM 对照 | 简化瓶颈 |
|---|---|---|
| 最终名称 | `scaleup_20261104_plain_s42` | `scaleup_20261104_bottleneck_s42` |
| 接口 | 原 prefix → action expert | 32 skill + 32 state query → action expert |
| 初始化 | B0 / 30000，公共参数一致 | 同 B0；query 沿用已有均值 + seed42 小噪声初始化 |
| 数据 | 原 50 任务标准数据 75% + 本批扩大 CF 25% | 完全相同 |
| CF 内 motion 来源 | 固定 8845/82800 = 10.682%（配对两支均计） | 完全相同 |
| S1 | 独立 1000 步，warmup200 后 LR 2.5e-5 持平 | 完全相同 |
| 主段 | 从各自 S1 参数加载，重置 Adam/EMA，9000 步 | 完全相同 |
| 主段 LR | warmup200，peak2.5e-5，9000 步衰减至1e-6 | 完全相同 |
| batch / EMA / seed | 64 / .99 / 42 | 完全相同 |
| 保存 | 总5000（主段4000）及总10000（主段9000） | 完全相同 |
| 主比较 | 固定总10000，5000只用于进度/恢复，不选最好checkpoint | 完全相同 |

`DATA_MANIFEST.json` 明确标记准备时数据未完成；实际开训读取目标包内的 `DATA_READY.json`。新数据路径是 `training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1`，不是旧包的别名。数据生成范围为 16 任务 × 50 固定私有场景尝试，另在三个现有 push recipe 上各做50固定尝试，合并旧数据；不按成功补 seed，不加入 release→close 新示范。最终实际成功量由数据生成结果决定。

扩大场景会改变 CF 内各类帧数量。`scale_data.py` 用 provenance 的 `is_motion_pair` 构造确定性帧索引，保持现有 push 配对帧采样份额；不按字幕猜来源，不复制 RGB。两臂使用同一 wrapper、同一映射、同一步骤字幕分布。

## 纯 FM 的含义

旧管线用 `ck_queries != 0` 决定是否切换步骤字幕，所以两臂均保留配置值4。模型内因此存在闲置 check 参数，但 `PlainFMPi0.compute_loss_and_metrics` 只计算原 prefix/action 前向和 FM，绝不调用 check 分支；瓶颈沿用 `craft_fm_only=True`。把 check 标量权重设0只是补充说明，不是靠乘零隐藏辅助前向。

两种实际 compute 函数使用同四路 RNG、同增强 key、同噪声、同 beta 时间分布、同32维 FM reduction。`CPU_CONFIG_CHECK.json` 记录配置差异、真实 compute 方法的小型确定性前向检查和帧混合检查；小型前向替代了巨型神经网络运算，不冒充完整 GPU 冒烟。

## 启动与资源

准备文件不自动开 GPU。有限队列 `finite_queue.py --run` 的顺序为：

1. plain 的同配方 50 步冒烟 → 独立 S1 1000 → 主段9000。
2. bottleneck 的同配方 50 步冒烟 → 独立 S1 1000 → 主段9000。
3. 各最终 checkpoint 完整后写 `runtime/eval_requests/*_10000_EVAL_READY.json`，全部完成后退出。

仅 A100-3；DATA_READY 不存在时只等数据，不锁卡。每项启动前复用现有 GPU 锁与实际进程检查，8张都空闲才运行，不杀当前 AUX03、不碰 A100-2。失败原件与日志保留。队列和训练runner持久记录 PID / exit，控制器重启后会接管尚在运行的子进程。

```bash
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
PY=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$PY" -B "$E/training/scaleup_20261104/check_config.py"
python3 -B "$E/training/scaleup_20261104/finite_queue.py"        # 只打印计划
python3 -u -B "$E/training/scaleup_20261104/finite_queue.py" --run
```

底层单项入口是 `launch.py --arm fm|bottleneck --stage s1|main --mode train`；默认 mode 为 inspect。训练队列仍须由根会话统一启用，本文档生成期间未启动。

速度暂按已知原 FM 约2.7秒/步作基线下界，瓶颈实测以50步冒烟为准；两臂各总10000，不为了匹配墙钟而改变优化步数。数据初始化、编译和数据生成另计，不把历史完整CRAFT的11秒/步套给 FM-only。按2.7秒/步计两臂纯优化至少15小时，瓶颈通常另有两条前缀的开销；实际 ETA 在 smoke 后更新。

## 推理接入

统一使用新的 `serve_scale.py`，复用已有 EAE 协议、图像/状态归一化、动作输出变换和10步普通采样。旧服务文件不修改。

```bash
"$PY" -B "$E/training/scaleup_20261104/serve_scale.py" \
  --interface raw_prefix --variant check \
  --checkpoint "$E/checkpoints/pi05_aloha_full_base/scaleup_20261104_plain_s42/9000" \
  --port PORT --ready READY_JSON
# 瓶颈只把 interface 改为 bottleneck、checkpoint 改对应新臂。
```

`op=infer` 普通采样；E0 的 `op=check` 只返回候选动作和中性占位分数，不调用未训练 check 头，必须 `--select first`。`op=score` 明确拒绝。新服务的响应和 metadata 带 `trained_check_head=false`，metadata 的 `check=false`，不会把配置保留的数据开关冒充训练过的检查器。

评测计划：`validation/scaleup_20261104/EVAL_PLAN.json` 和同目录模型注册表。最终同机同批比较两个新权重；不把旧 FM/旧批次替代为本批基线。H20 新权重、数据和结果应写真实共享 `/data/yandong_claude_xfer/fore_eae/`，本 A100 队列没有部署 H20 本地落点。

## 文件边界

所有改动都在此新目录。`pi0.py`、`train.py`、冻结 CRAFT 代码、四个历史评测入口不改。训练 runtime 借用现有 serial/progress/leaf-finite 组件；两臂 FM-only 路径均只更新一次 Adam/EMA。保存适配器按真实 update count 命名，修正旧 trainer 中循环下标和 update count 差1的情况，因此总5000确实对应1000+4000次更新。

## 2026-11-04 速度修订

新两臂常规STEP.json在前3步及每10步写入，非有限值和schema始终写入；每步数值检查与训练数学不变。CF复用每GPU编译缓存，push每5对动态分配至8GPU。见SPEED_CHANGES.json及DATA_SPEED_CPU_CHECK.json。当前s43不改。
