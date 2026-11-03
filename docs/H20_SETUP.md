# H20-4 / H20-3 使用说明（2026-10-23）

> **2026-11-03 用户更新：** 新数据集、checkpoint、持久缓存、结果和中转产物统一写真正共享的 `/data/yandong_claude_xfer/fore_eae/`。下文 `~/a100root` 是历史本地环境镜像方案，不再作为新数据落点。`a100ns.sh` 内的 `/data/yandong.wang/workspace` 实际映射本地盘，不代表共享。三份历史训练数据的位置与迁移见 [H20_SHARED_STORAGE_20261103.md](H20_SHARED_STORAGE_20261103.md)。

## 1. 现状

- **硬件**：H20-4 和 H20-3 各有 8 张 H20-3e（141 GB 显存），2026-10-23 时空闲。175 核，1.7 TB 内存，Ubuntu 22.04，驱动 570，带 NVIDIA Vulkan ICD（SAPIEN 渲染需要）。
- **存储**：
  - `/data` 是 H20 集群自己的 NFS，与 A100 **不共享**，剩余空间不多（98%，约 770 GB 可用）。
  - `/data/yandong.wang/workspace` 的属主是 congquan.zhang，我（uid 1016）没有写权限。
  - 根文件系统（`/home/yandong.wang` 所在）有 4.7 TB 可用，是容器盘，**容器重启后可能丢失**。结果要及时同步回 A100。
- **网络**：
  - H20 能直接访问 HuggingFace、PyPI、GitHub，HF 下载约 31 MB/s。
  - A100 与 H20 之间不通，只能经过本机（用户的电脑）中转。中转约 1.6–4 MB/s，本机必须保持在线。
- **SSH**：H20 只接受密码或 keyboard-interactive 登录，所以只能复用 GPT 建好的 control master：
  ```
  ssh -S /home/yandongwang/Documents/Codex/2026-10-23/zhe/work/ssh-control/h20-4 -o BatchMode=yes xtalpi-yandong-H20-4 '<cmd>'
  ssh -S .../ssh-control/h20-3 -o BatchMode=yes xtalpi-yandong-H20-3 '<cmd>'
  ```
  master 进程断了以后需要用户重新登录。

## 2. 目录布局：用 unshare 还原 A100 的绝对路径

venv、checkpoint 路径和各个 spec 里都写死了 `/data/yandong.wang/workspace/...`。H20 上不能写这个目录，也不能挂载 FUSE，但可以用无特权的 user namespace 做 bind mount：
- A100 的文件镜像到 `~/a100root/<A100 上的绝对路径>`；
- 用 `~/a100ns.sh <命令>` 运行，它会在私有挂载命名空间里，把 `~/a100root/data/yandong.wang/workspace` 绑定到 `/data/yandong.wang/workspace`。
- 命名空间里看到的属主是 root，在外面写出的文件仍属于 yandong.wang。
- 已验证：venv 的 python 能运行，GPU 可见，可以写文件。

```
~/a100ns.sh bash -c 'cd /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval && <JAX 或 SIM python> ...'
```

注意：在命名空间里，H20 原来的 `/data/yandong.wang/workspace`（ENPIRE 相关目录）会被遮住，命名空间外不受影响。

## 3. 复制工具：`~/workspace/fore/relay/relay_copy.py`（本机）

```
python3 relay_copy.py a100:/abs/src h20:/home/yandong.wang/a100root/abs/src [--batch-gb 3] [--exclude '*/__pycache__/*'] [--dry-run] [--overwrite]
python3 relay_copy.py h20:/abs/src a100:/abs/dest          # 反方向：把结果拷回 A100
```

- **不会覆盖**：目标上已有且 sha256 相同的文件直接跳过；sha256 不同的报告为冲突并跳过，除非加 `--overwrite`。
- **为什么要经过本机磁盘暂存**：测试时 ssh→ssh 直接管道传输丢了数据（100 MB 只收到 98.1 MB）。所以每批文件先落到本机 `~/.cache/relay_copy`，再上传到目标，最后在目标上逐文件校验 sha256，失败的批次自动重试 3 次。
- 本机只剩约 20 GB 空间，`--batch-gb` 不要超过 4。
- 符号链接按原样（目标路径不变）重建。**目标指向镜像目录之外时，不会自动复制目标**（robotwin-sim 的 torch 就是这样），要单独复制。
- 没有读权限的源文件会跳过并打印出来，例如 libero-a100 根目录下的 `tmpqgkprfjk`。
- A100 上 ssh 会把远端的 stderr 合并进 stdout，所以远端脚本只往 stdout 写结构化输出。
- 主机名：`a100` 指 A100-2，NFS 与 A100-3 共享；`h20` 指 H20-4；`h20-3` 指 H20-3。

## 4. 进度

- [x] cpython（`fore/v2/tools/python`）已镜像，python 在命名空间里能运行。
- [x] openpi-fore-v2 环境（8.0G，67 分钟，约 2 MB/s）和 openpi 源码（`fore/benchmarks/openpi-fore-v2`，可编辑安装依赖它）已镜像。在 H20 上验证：jax 0.5.3 能看到 CudaDevice，`import openpi, openpi_client, openpi.training.config` 正常。
- [x] robotwin-sim（2.4G）已镜像。注意它的 `bin/python` 链接到 libero-a100 的 python，所以 libero-a100 传完之前不能用。
- [x] libero-a100（2.9G，35 分钟）已传完。
- [ ] robotwin-sim 里的 `torch`、`triton`、`nvidia`、`torchvision`、`torchgen`、`functorch` 是**符号链接**，指向另一个环境 `shared/envs/starvla-a100/.../site-packages`。所以只传 libero-a100 时，H20 上导入到的是 libero 自带的 `torch 2.6.0+cpu`，A100 上是 `+cu124`。
  - 正在用 `sync_torch.sh` 传这 6 个目录，共约 4.7G，日志在 `sync_torch.log`。
- [x] Vulkan：H20 的 NVIDIA ICD 在 `/etc/vulkan/icd.d/nvidia_icd.json`，SAPIEN 默认找 `/usr/share/vulkan/icd.d`，会报警告。运行仿真时要设置 `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`，渲染已验证（见下）。
- [ ] RoboTwin2 的 assets：
  - `objects`（4.4G）和 `background_texture`（11G）由 `~/h20_dl_assets.sh` 在 H20 上直接从 HF 下载，objects.zip 3.7G 只用了 2 分钟。
  - H20 没有 `unzip`，所以由 `~/h20_unzip_assets.sh` 等下载结束后用 `python -m zipfile -e` 解压。日志在 H20 的 `~/logs/{dl,unzip}_assets.log`。
  - 代码、`envs/curobo` 和 `assets/embodiments`（curobo 的 yml 里写的是绝对路径，所以从 A100 复制）由 `sync_robotwin.sh` 在 torch 传完后经中转复制。
  - 注意：HF 上的 objects 可能比 A100 上的新，解压后要抽查几个文件的 sha，确认和 A100 一致。
  - **2026-10-23 已完成并核对**：
    - objects 共 9367 个文件，background_texture 共 11000 个，文件列表与 A100 完全一致（H20 上只多一个 `.DS_Store`）。
    - 每个目录随机抽 60 个文件，sha256 全部相同。
    - zip 包留在 `assets/_hf/` 下，共 14G，可以删除。
- [ ] checkpoint：B0 的 params 约 12G，s3v2 和 checkQ 各约 12G，按中转速度每个约 1–2 小时，按需复制。
- [x] RoboTwin2 代码、`envs/curobo`、`assets/embodiments`（`sync_robotwin.sh`，1462 个文件，1.04 GB，8.7 分钟，无冲突）。
- [x] torch 的 6 个符号链接目录（`sync_torch.sh`）和 `starvla-a100/.../cusparselt`（手动复制）。H20 上 `torch 2.6.0+cu124`，`cuda.is_available()` 为 True。
- [x] 仿真 worker 的其余依赖（`sync_simdeps.sh`，无冲突）：`eae_launch.sim_environment` 里 PYTHONPATH 的 4 个目录、B0 run 的官方评测目录（只含代码，不含 `official_episodes` 和 `logs`）、`E/eval` 的代码和场景面板（不含 `results`）。另外补了：
  - `20260929_method_pilot/feedback_keep_strength_cohort_v1/runtime`（evaluate.py 会把它加进 sys.path）；
  - `20261010_v14_benchmarks/*.py`（11 个顶层文件，evaluate.py 要导入其中的 `download_official`）。这个目录整体很大，不要整个复制，用 tar 加 sha256 单独传。
- [x] **渲染已验证**：在 SIM python 里 `sapien.render.RenderSystem('cuda:0')` 正常。必须设置 `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`，否则报 "failed to find a rendering device"。`eae_launch.sim_environment` 写死的是 A100 的 `/usr/share/vulkan/icd.d/...`，在 H20 上启动 worker 时要覆盖这个变量（不修改 eae_launch.py，在外面包一层）。
- [x] **cuRobo 已在 H20 上重新编译并验证**（见下）。A100 上编译的扩展（`envs/curobo/src/curobo/curobolib/*.so`）只有 sm_80，H20 是 sm_90，运行时报 "no kernel image is available for execution on the device"。做法：
  1. 复制 CUDA 12.4 工具链 `shared/envs/cuda-12.4`（2 GB，`sync_cuda.sh`）；
  2. 把 H20 上原来的 5 个 `.so` 移到 `curobolib/_sm80_from_a100/` 备份；
  3. 在命名空间里设置 `CUDA_HOME=.../cuda-12.4 TORCH_CUDA_ARCH_LIST="8.0;9.0"`，在 curobo 目录执行 `python setup.py build_ext --inplace --force`。
     - 还要设置 `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.7.8`。复制过来的源码目录不是 git 仓库，没有这个变量 setuptools_scm 会报错。
     - 以上都写在 H20 的 `~/h20_build_curobo.sh` 里，用 `~/a100ns.sh bash ~/h20_build_curobo.sh` 运行，约 8 分钟。
  - 只改 H20 上的副本。以后如果用 relay_copy 再从 A100 同步 curobo，这 5 个文件会显示为冲突并跳过，这是预期的，不要加 `--overwrite`。
  - **重编以后，IK 正常，但 MotionGen（轨迹优化）报 "CUDA error: an illegal instruction"**，出错位置在 `lbfgs_step_cu.forward`，开不开 CUDA graph 都一样。可以用独立的复现脚本 `E/scratch/curobo_test.py`（IK）和 `curobo_test2.py <0|1>`（franka 的 MotionGen）来查。
    - 原因：`lbfgs_step_kernel.cu` 和 `line_search_kernel.cu` 第二级 warp 归约的写法有问题。mask2 只包含 lane < elems，但实际执行 `__shfl_down_sync(mask2, ...)` 的是整个 warp 0，还会读 lane ≥ elems 的未初始化数据。这是未定义行为，A100 上碰巧能跑，H20（sm_90）上直接报错。
    - 补丁 `~/patch_curobo.py <curobolib/cpp 目录>`（只用于 H20，原文件保存为 `*.cu.orig`，每次都从 `.orig` 重新生成，可以重复运行）：
      - lane ≥ elems 的值置为 0；
      - shuffle 改用 FULL_MASK；
      - line_search 原来只让 lane < elems 执行这段代码，改成整个 warp 0 都执行。第一版补丁漏了这一处，FULL_MASK 的 shuffle 等不到其余 lane，结果 `wolfe_line_search` 死循环（GPU 100%，不报错）。这是用 `python -X faulthandler` 加 `faulthandler.dump_traceback_later` 定位出来的。
    - 补丁只修了归约写法，数学结果不变：原来 lane ≥ elems 的值本来就不应该参与求和。
    - **结果（2026-10-23 18:35Z）**：打补丁后重编，`curobo_test2.py` 不开和开 CUDA graph 都是 `plan success True`。日志在 H20 的 `~/logs/curobo_round.log`，脚本是 `~/h20_curobo_round.sh`。
- [x] **冒烟测试通过（2026-10-23 18:42Z）**：`E/scratch/sim_smoke.py`（建一个官方场景、四个相机渲染、专家回放、check_success），用 `E/scratch/run_smoke.py <gpu> <task> <episode> <out.npz> [VK_ICD]` 以 worker 相同的环境启动。
  ```
  ~/a100ns.sh bash -c 'cd $E/scratch && $SIM run_smoke.py 0 click_bell 0 $E/scratch/smoke_h20.npz /etc/vulkan/icd.d/nvidia_icd.json'
  ```
  与 A100-3 的参照 `scratch/smoke_a100.npz` 对比（click_bell 第 0 回合，seed 100000）：

  | 项目 | A100 | H20 |
  |---|---|---|
  | 专家 plan_success / check_success | True / True | True / True |
  | 初始 qpos | — | 与 A100 逐位相同（最大差 0.0） |
  | 四个相机（240×320）像素均值 | head 244.83，front 231.64，left 235.63，right 235.49 | 相同 |
  | 逐像素差 | — | 平均 0.02–0.03，最大 1 个灰度级 |
  | 建场景耗时 | 98.9 s | 25.1 s |

  - 日志里的 "missing pytorch3d" 在 A100 上也一样（这个环境本来就没装 pytorch3d），不影响。
  - 结论：H20 上的仿真与 A100 一致，可以跑 E0/E1 的 sim worker。还缺 checkpoint（见上），以及在 H20 上启动策略服务的验证。
- [ ] LIBERO：π0.5 LIBERO 官方 checkpoint 可以在 H20 上直接从 openpi 公共存储下载，LIBERO / LIBERO-plus 从 GitHub 和 HF 下载，不需要中转。
