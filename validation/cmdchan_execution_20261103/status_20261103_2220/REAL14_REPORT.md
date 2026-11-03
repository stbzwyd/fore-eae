# cmdchan3000 固定16条真实样本的14/18维拆分

2026-11-03 22:25北京完成，H20-4 GPU0，只读前向，55.44秒，EXIT=0。原模型/训练源码未修改，GPU双调度锁随进程退出释放。

采用固定种子20261103选择8个不同段的branch（arm/motion/object/true各2）、4个CF preserve、4个base preserve；同一观测、动作、noise/time seed37，无训练图像增强，保留原目标的完整50帧。样本索引、段名、caption、输入SHA和时间步见REAL14_RESULT.json。它是一个训练样本小批诊断，不是全训练日志分解，也不是rollout评测。

| 样本组与维度 | FM42 MSE | channel3000 MSE | 变化 |
|---|---:|---:|---:|
| branch8，执行14维 | 0.00713535 | 0.00530182 | 降低25.70% |
| branch8，填充18维 | 0.00004409 | 0.00004379 | 降低0.68% |
| preserve8，执行14维 | 0.01786307 | 0.01812510 | 上升1.47% |

按14/32、18/32加权，本批branch总误差下降的99.979%来自执行14维。8条branch中7条改善、1条变差；变差的是true原指令段，6条反事实样本均改善。各kind只有2条，不据此推断该类整体表现。

执行14维delta RMS：branch=0.045164，preserve=0.004462，幅度比约10.12；这是速度场修改量，在归一化动作空间中，不是关节角度或任务成功率。保持样本的目标误差小幅上升应如实保留，不能写成已证明执行不下降。

加载FM42与channel3000后，对非cmdchan的54个参数叶逐一比较，全部精确相同，因此本前向内的v_base对应实际冻结FM42。前向脚本直接返回v_base、delta、u，避免两个独立编译图差值带入本次维度归因。

本地证据：REAL14_RESULT.json、REAL14_READBACK_FINAL.json、probe_real14.py。共享原件与逐维数组：`/data/yandong_claude_xfer/fore_eae/validation/cmdchan_execution_20261103/status_20261103_2220/real14_probe/RESULT.json` 与 `VECTORS.npz`。
