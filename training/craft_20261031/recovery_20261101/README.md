# CRAFT 显存修复，2026-11-01

原 `runtime/jobs/smoke20` 在首步完成前 OOM，失败原件保持不变。
本目录所有重试使用新文件名；不能将编译成功或 CPU 通过写成 GPU 冒烟通过。

## 实现

`training/loss_variants/craft_memory_20261101.py` 是原 CRAFT 的子类。
整段前缀使用 rematerialization，四个对比候选通过 scan 循环执行并累加共享参数梯度。
参数树、batch、数据、随机数、所有损失项及其系数、梯度截断保持不变。
没有修改受保护源码，也没有覆盖最初的 CRAFT 实现。

单独 remat/scan 的估算仍超显存，因此继续把四项梯度串行累加；每步只做一次 Adam/EMA。
单体串行图总估算仍为约 123 GiB，保留此失败候选，不用于单卡冒烟。
最终单卡路径将四项梯度编译为独立调用，Adam/EMA 状态存放主存，完成四项后一次更新。
GPU 仍执行完整 batch8 的全部模型梯度，没有冻结或减少参数。平台分配器在阶段间释放临时缓冲。
8 卡仍用 GPU FSDP 优化器，先按原顺序完成 50 步验证。

## 验证及重试

- `compile_memory.py`：真实 3B、batch 8 的训练步，仅用形状编译，包含 Adam、EMA。
  attempt1 是诊断工具的 `ArgInfo` 类型检查兼容问题，没有执行训练；
  attempt2 只在形状编译探针内关闭类型检查，正常训练保持原类型检查。
- `audit_memory.py`：真实小 Gemma，检查全目标、每个参数梯度、掩码、瓶颈、梯度路由和采样。
  attempt1 总损失完全相同，全梯度最大差 1.49e-8，但前缀比较混用 eager 和 JIT，未通过逐位判据。
  attempt2 将两侧统一为 JIT，仍使用逐位相等判据。失败记录不删除。
  attempt3 改为动态参数/观测的同图比较，掩码通过；随后发现新初始化的小模型 adaRMS 门控全零，
  无法有效检验技能梯度。attempt4 仅在 CPU fixture 中使用相同非零门控，模型合同全部通过。
  真实训练始终恢复原 B0 权重，不使用此 CPU fixture 的门控设置。
- `CPU_SERIAL_attempt2.json`：非零门控下串行目标的 Adam、EMA 更新对照通过。
- `compile_staged.py` / `audit_staged.py`：独立执行各项梯度的显存估算与原更新对照。
- 数据和旧服务实现未改，原合同 5/6/7 的来源 SHA 逐一重核；其余合同在新实现上重测。
- `launch.py` 和 `queue_memory.py` 只有在新的八项 CPU 验收记录存在且源码 SHA 一致时才可执行。
  新 GPU 尝试目录加 `_mem1`，原 smoke20 失败目录保持原状。
  队列继续遵守独占 GPU 锁、A100 评测 drain、单卡 20 步、8 卡 50 步和原三段训练顺序。
  同时修正日志收尾检查：必须实际记录训练步及有限 loss，不能将空日志当作有限值通过。
  额外写入独立原子 `STEP.json`，避免 NFS stdout 可见性延迟影响实际步数验收。

## 当前状态

见本目录最新 `CPU_MEMORY_attempt*.json`、`COMPILE_MEMORY_attempt*.json` 和原 runtime/CURRENT.json。
本文记录的是实现和验收设计，不提前宣告修复成功。

## 单卡实际通过，2026-11-01 16:35 北京

`SMOKE20_PASS.json`：20/20实际有限更新、exit=0、checkpoint保存完成；采样峰值73.23GiB/80GiB。原OOM已在单卡全目标冒烟中排除。队列自动进入WAIT_ALL_GPU；8卡试跑及正式训练尚未开始，保留GPU7变体campaign自然结束。
