# CRAFT FM 执行维 / padding 维拆分

独立只读诊断，不修改正在训练的源码、参数、优化器或队列。

- 输入：`training/craft_20261102_nan_diagnosis/BATCH_EXPORT.json` 的两批真实训练配方样本，共 16 行。每次前向 batch=1，全部 50 个时间步。
- 对照：`craft_20261101_obj14_s1_s42/1000/params` 和后续 `craft_20261101_obj14_full_s42/4000/params`。两者均为 EMA checkpoint。
- 固定每行噪声和时间步。默认 `train=False`，图像不随机增强；可选 `--train-augmentation`，两次必须一致。
- 仅调用 `_prepare` 和 `_velocity`，不算任何辅助损失，不反向传播。
- FM 目标为 `noise - actions`。后 18 维动作虽然是零，其 FM 目标是 **noise**，不能误用零作目标。
- 总误差分解：`FM32 = (14/32)*MSE_real14 + (18/32)*MSE_padding18`。比较上涨来源时使用这两个加权贡献的差值，而不是比较两个组均值的大小。

每一行完成立即写入 `rows.jsonl`，包括噪声键、时间步、32 维 MSE、两组均值和加权贡献；`progress.json` 随时显示进度和技术错误。完整结果是 `result.json`，输入/代码/权重元数据来源写入 `provenance.json`。新执行目录必须不存在，历史结果不覆盖。

```bash
PY=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
"$PY" "$E/eval/craft_fm_split_20261102/probe.py" check
"$PY" "$E/eval/craft_fm_split_20261102/probe.py" run \
  --checkpoint "$E/checkpoints/pi05_aloha_full_base/craft_20261101_obj14_s1_s42/1000" \
  --output-dir "$E/eval/craft_fm_split_20261102/s1_cpu16" \
  --backend cpu --cpu-threads 16 --max-samples 16 --noise-repeats 1
# 第二次使用 full/4000 checkpoint 与新 output-dir，其余参数保持相同。
"$PY" "$E/eval/craft_fm_split_20261102/probe.py" compare \
  --before "$E/eval/craft_fm_split_20261102/s1_cpu16/result.json" \
  --after "$E/eval/craft_fm_split_20261102/full4000_cpu16/result.json" \
  --output "$E/eval/craft_fm_split_20261102/s1_to_full4000.json"
```

这是小样本、同输入的 checkpoint 诊断。EMA checkpoint 的差异不能直接等同训练日志中随机 batch、原始训练参数的 FM 上涨。归一化 FM 误差也不能直接换算成机械臂位置精度，行为影响仍需 rollout 评测。
