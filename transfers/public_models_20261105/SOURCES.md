# 公开 RoboTwin checkpoint（2026-11-05）

用户已经有 π0.5；这次只补 π0 和 X-VLA，保存到两组集群各自共享的真实目录 `/data/yandong.wang/ckpt`，不建链接、不使用 GPU。

| 模型 | 核实来源 | 用途范围 | 下载体积 |
|---|---|---|---:|
| X-VLA | [RoboTwin 官方 cotrain/X_VLA](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/a967b852afa21a9cbf19a198f7e653109042e87c/cotrain_ckpt/X_VLA) | RoboTwin 多任务；末端执行器动作，使用 X-VLA 的评测适配器 | 3,208,072,678 B 压缩包；解压后约 3.522 GB |
| π0 | [RLinf-Pi0-RoboTwin-SFT-adjust_bottle](https://huggingface.co/RLinf/RLinf-Pi0-RoboTwin-SFT-adjust_bottle/tree/92684e50dca1a5f75adc8d332046c4cf4fa7a3d0) | **仅 adjust_bottle / demo_clean**，不能当作 50 任务联合训练模型 | 8,067,741,880 B |

π0 的来源由 [RLinf 官方 RoboTwin 文档](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/robotwin.html) 的下载命令确认。RoboTwin 官方 cotrain 目录有 Pi_05 和 X_VLA，未找到 Pi0 多任务目录。此次未把社区模型或官方通用 pi0_base 冒充 RoboTwin 多任务 checkpoint。

每个文件的固定版本、URL、精确字节数、HF LFS SHA256（小文件使用 Git blob SHA1）保存在 `MANIFEST.json`。各模型目录另有 `SOURCE_MANIFEST.json`，完成后有 `DOWNLOAD_COMPLETE.json`。X-VLA 保留压缩包，并在 `checkpoint/` 下解包；解包结果记录在 `EXTRACTED.json`。

## 运行状态和恢复

两台机器分别运行下载器，实时状态均写在本目录的 `STATE.json`。状态只有完整哈希验证和解包通过后才会成为 `COMPLETE`。`STARTED.json` 记录 PID、启动时钟和日志，不能只按进程名终止。

- H20-4：`python3 download.py`，串行断点续传；现有速度足够。
- A100-3：`python3 download_parallel.py`，每个大文件最多 4 条 HTTP Range 请求。保留串行已有的 `.partial` 作为前缀；每块检查 HTTP 状态、字节范围和长度，拼完后检查远端给出的完整 SHA256。全部通过才原子改名并清理自己的临时分块。
- 两条路径使用同一个 `download.lock`，防止本机多写者。重启时直接重复相同命令，会复用已验证文件和分块。
- 共享盘保留至少 150 GiB。目标目录必须是真实目录，拒绝符号链接。
- 脚本和日志在项目的 `transfers/public_models_20261105/`；权重不提交 Git。

X-VLA 实际加载目录：`/data/yandong.wang/ckpt/xvla_robotwin_cotrain/checkpoint/RoboTwin-cotrain-aloha_agilex-ee-0/ckpt-30000`。

π0 实际加载目录：`/data/yandong.wang/ckpt/pi0_robotwin_adjust_bottle_sft`（PyTorch safetensors，RLinf/OpenPI 相应适配代码）。
