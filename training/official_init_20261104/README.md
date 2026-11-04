# 官方 π0.5 初始化的瓶颈后续实验

用户已明确指的是 **官方 π0.5**。只增加一个 seed42 瓶颈臂，回答“从开始适配 RoboTwin 时就带上瓶颈，是否比先得到 B0 再加瓶颈更合适”。当前所有训练和评测继续，不重启、不替换。

对照复用本轮 `scaleup_20261104_bottleneck_s42`。两者的数据、32技能+32状态query、纯 FM、全参数微调、优化器、学习率、两段日程和新增10000步相同，只更换初始化来源。当前扩面 FM/瓶颈对照仍负责回答结构差异，不在本项再增加官方 FM 臂。

必须区分：B0 初始化额外包含先前30000步 RoboTwin 微调，官方初始化没有。因此本项是**初始化路线比较、同后续预算**，不是总生命周期训练算力相等的比较。官方初始化仍继承预训练 VLA，不是随机从零训练。

## 来源和训练

官方权重目录：

`../20261019_pi05_control_confirmation/assets/pi05_base_official_jax/params`

原下载清单的来源是 `gs://openpi-assets/checkpoints/pi05_base/params`，完整收据在该目录上一级 `source_receipt.json`。准备脚本检查实际文件存在和大小，使用 Orbax 元数据读取全局参数形状；不能误用 `_METADATA.write_shape`，它在 B0 FSDP checkpoint 中是单写入者分片大小。

官方与 B0 的51个主体参数叶子形状一致，包括视觉编码器、语言模型、动作专家、动作输入/输出投影和时间 MLP。新增 query 独立初始化为 **官方文字embedding均值 + N(0,0.02²)**，seed42。独立缓存为 `query_init_mean_official_pi05.npy`；不复用 B0 的均值。预备阶段只分块读取官方embedding，未加载完整3B模型。

| 阶段 | 名字 | 更新数 | 初始化 |
|---|---|---:|---|
| s1 | officialinit_20261104_bottleneck_s1_s42 | 1000 | 官方 π0.5 + 新query |
| main | officialinit_20261104_bottleneck_s42 | 9000 | 本臂s1的1000步参数，重置优化器 |

数据直接使用 `training/scaleup_20261104/DATA_MANIFEST.json`：75%标准数据、25%扩大CF，CF内部motion-pair份额8845/82800；不另造数据分布、不切回旧包。batch64、8卡、EMA0.99、warmup200、峰值LR2.5e-5等与本轮 B0-init 瓶颈完全一致。正式最终checkpoint名字为 main/9000，对应本项总10000次更新。

## 接入

独立 `launch.py` 在进程内复用扩面实现，旧源文件不改。`--arm` 可以省略，默认只有 bottleneck；`--mode` 默认 inspect。后续看门狗负责等待**本轮scaleup训练及评测链到达终态**、确认 A100-3 全8卡空闲后，按 GPU 锁顺序接续；本目录准备脚本不启动任何队列。

```bash
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae

# CPU检查配置；不训练。
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$JAX" -B \
  "$E/training/official_init_20261104/launch.py" --mode inspect --stage s1

# 由后续看门狗持有8卡锁时使用，当前不要执行。
"$JAX" -u -B "$E/training/official_init_20261104/launch.py" \
  --mode train --stage s1 --smoke-steps 50
"$JAX" -u -B "$E/training/official_init_20261104/launch.py" --mode train --stage s1
"$JAX" -u -B "$E/training/official_init_20261104/launch.py" --mode train --stage main
```

启动器本身也要求本轮两臂训练完成的 `scaleup_20261104/runtime/EVAL_READY.json`；后续watch承担更严格的评测链交接和空卡检查。训练完成后继续使用相同冻结场景，B0-init瓶颈与official-init瓶颈在同机同批比较 E0、标准E1和CF未见任务面板。

CPU准备输出为 `PLAN.json` 与 `preparation_*` 中的来源、query均值和配置差异记录。配置检查允许的差别只有实验名、初始化checkpoint路径、独立query均值路径。已有失败尝试保留为工程修复记录，不计入行为实验结果。
