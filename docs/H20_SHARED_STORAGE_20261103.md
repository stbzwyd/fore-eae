# H20 数据实际位置与共享存储规则

2026-11-03 用户规定：H20 数据今后统一保存在真正的共享 `/data`，不再按机器放在本地盘。此文替代旧 H20_SETUP 中以本地镜像作为新数据落点的做法；原有环境与运行中任务保留。

## 已实测的物理位置

H20-3、H20-4 的 `/data` 都挂载 `10.33.3.189:/mnt/workspace`（NFS）。核查时共享盘可用约 5.5 TB（十进制）。两机 `/home/yandong.wang/a100root` 均是各自本地容器盘，非共享，也不是指向 `/data` 的软链接。

三份历史训练数据在 **H20-3**，公共前缀为：

```text
/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/
```

| 数据 | 前缀下相对路径 | 历史约数 |
|---|---|---:|
| CF 包 | `cf_demos/dev8_ep0_29_plus_motion_20261026/` | 54G |
| 基础 LeRobot 数据 | `h20_public_base_20261026/lerobot/` | 140G |
| Hugging Face Arrow 缓存 | `h20_public_base_20261026/hf_datasets_cache/` | 156G |

还需同组保存 `h20_public_base_20261026/BASE_DATA_READY.json`。本次核查时，这些目录在 H20-4 的本地镜像不存在，共享目标也尚不存在；复制后的实际状态以迁移记录为准，不将启动复制写成已完成。

CF 的早期压缩包曾保存在共享 `/data/yandong_claude_xfer/data_bundles_20261026/`，随后在 H20-3 本地镜像解包合并。LeRobot 从公开数据重建时，以及 HF 缓存生成时，工作目录都指向本地镜像。因此它们并不全是直接从 A100 传来的三份文件。

## 为什么旧日志看起来也在 /data

`~/a100ns.sh` 在私有挂载命名空间内，将：

```text
/home/yandong.wang/a100root/data/yandong.wang/workspace
```

挂载成 `/data/yandong.wang/workspace`，用来兼容 A100 的环境和代码绝对路径。程序看到的逻辑路径以 `/data` 开头，但文件实际仍写在本机 `/home`。以后不能仅凭程序日志里的路径判断数据是否共享。

## 新的固定落点

```text
/data/yandong_claude_xfer/fore_eae/
```

三份数据的新公共前缀：

```text
/data/yandong_claude_xfer/fore_eae/training/
```

相对路径与上表一致。新训练的 `--cf-demos`、`--lerobot-home`、`--dataset-cache` 直接指向共享目录。其他新 checkpoint、持久缓存、结果与中转产物也放在此共享项目根下；如需兼容旧代码路径，使用指向共享盘的链接，不复制成每机一份。

H20 的 `/data/yandong.wang` 属主为其他用户、当前不可写；`/data/yandong_claude_xfer` 属于我们且可写。共享根不受现有 `a100ns.sh` 对 workspace 的挂载遮蔽。

## 执行记录

- 存储规则已写入 A100 的 `workspace/AGENTS.md`、本实验 `AGENTS.md` 和共享根 `AGENTS.md`。
- 三份数据依 `G4_PROGRESS` 的 `claude-cmdchan-data-20261103` 从 H20-3 本地直接复制到 NFS，不经电脑、不再拷到 H20-4 本地；保留源文件，不包含 `raw_zip`。脚本与运行记录位于 `transfers/h20_shared_data_20261103/`。
- 当前已在进行的 full9000 checkpoint 传输保留原落点和断点。后续新 checkpoint/结果采用共享落点，避免中途改目录破坏已有传输。

2026-11-03 16:33 北京：复制进程已在 H20-3 启动，PID 9636。源清点共 373,578,806,533 字节（约 347.9 GiB），2845 个普通文件、无符号链接。16:33:49 回读已写 11.61 GB，状态为 COPYING，无错误；这是进行中状态，尚非复制完成。共享状态文件为 `/data/yandong_claude_xfer/fore_eae/transfers/h20_shared_data_20261103/STATE.json`。源文件保留。
