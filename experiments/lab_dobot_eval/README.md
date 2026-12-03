# Dobot CR5A 四任务 30k checkpoint 评测

同一个 OpenPI WebSocket 客户端可以评测 π0、π0.5 和双路。运行 GPU 推理服务的机器需要这份代码。机械臂控制机只需要现有的 OpenPI 客户端，以及能访问服务的网络。

## 在 GPU 机器上启动

在本仓库根目录执行命令。已有匹配的 OpenPI 环境时可直接使用它的 Python。新环境可按本次训练所用的上游提交安装依赖，需要 `uv`、Python 3.11 和支持 CUDA 12 的 NVIDIA 驱动。

```bash
git clone https://github.com/Physical-Intelligence/openpi.git ../openpi-runtime
git -C ../openpi-runtime checkout 215abfb217dbac7d5f1273282331b9b1866c0479
GIT_LFS_SKIP_SMUDGE=1 uv sync --project ../openpi-runtime --locked --python 3.11
```

将 `CKPT_ROOT` 设为权重 ZIP 解压后的顶层目录，目录里应能看到 `lab_dual/`、`lab_pi05/`、`lab_pi0/`。服务从选中 checkpoint 的 `params/` 和 `assets/` 读取权重和归一化统计。首次启动还会读取 OpenPI 的 PaliGemma tokenizer。离线环境可预先将 `paligemma_tokenizer.model` 放在 `${OPENPI_DATA_HOME:-$HOME/.cache/openpi}/big_vision/`，本次使用文件的 SHA-256 为 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`。

```bash
CKPT_ROOT=/path/to/20261130_lab_pi0_pi05_dual
../openpi-runtime/.venv/bin/python experiments/lab_dobot_eval/serve.py \
    --arm dual --checkpoint "$CKPT_ROOT/lab_dual/dual_base_s42_30k/30000" \
    --host 0.0.0.0 --port 8000
```

| 测哪个模型 | `--arm` | 相对于 `CKPT_ROOT` 的目录 |
|---|---|---|
| 双路 | `dual` | `lab_dual/dual_base_s42_30k/30000` |
| π0.5 | `pi05` | `lab_pi05/pi05_base_s42_30k/30000` |
| π0 | `pi0` | `lab_pi0/pi0_base_s42_30k/30000` |

双路使用独立的 32 个技能查询和 32 个状态查询。状态分支接收去掉任务文字的状态提示。使用对应的 `--arm` 会构造训练时的模型，并严格检查权重结构。三个模型均采用 10 步流匹配采样。

## 在评测端调用

下面的调用只产生预测。把 `policy_host`、两张 RGB 图像、当前状态和英文任务指令换成评测端的实测值。

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host=policy_host, port=8000)
assert client.get_server_metadata()["arm"] == "dual"
actions = client.infer({
    "images": {"head": head_rgb, "left": wrist_rgb},
    "state": tcp_state,
    "prompt": task_instruction,
})["actions"]
assert actions.shape == (50, 8)
```

`head` 是场景相机，`left` 是单臂腕部相机。两者可直接传 HWC 的 uint8 RGB 图像。状态和输出共用八维顺序 `[x, y, z, qw, qx, qy, qz, gripper_width]`。每行表示一个绝对末端目标，训练数据为 30 Hz。执行端应沿用采集时的坐标系、位置和夹爪宽度单位，并在将预测四元数送入控制器前将其归一化。
