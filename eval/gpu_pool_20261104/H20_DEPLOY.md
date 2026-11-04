# H20 空卡派工入口

`h20_dispatch.py` 是新 CPU 调度入口，不修改模型、训练配方、冻结评测 worker、场景判定和既有报告协议。原 early/hard 的两个 GPU 上限改成使用指定节点真正空闲的卡（默认最多 8 卡）。

优先级只作用于新分配：已注册、checkpoint 和 receipt 就绪的 s43 E0 优先；六项 E0 都到终态后 s43 E1 优先。未注册、仍在训练或权重未就绪不会锁住全池；已有 GPU 作业继续自然结束。early16 优先于 hard8，每项分配都保留两套 GPU 锁、显存不超过 256MB、无 compute process 的检查。

H20-4 保持原 comparison group 全部模型、机器、batch、场景和噪声不变。H20-1/2/3 仅协助共享 expert 场景生成，不启动模型评测，不拆散比较组。所有节点使用共享 scene claim，且尊重原生成器的 task.lock。

新 `scene_piece.py` 复用原生成器：只在完成一个候选、关掉仿真并持久保存 progress 后返回，下一次从原 next_index 继续；没有修改种子、专家筛选、动作、caption、cache 内容或 plan SHA。这样 s43 可在候选边界获得下一张空卡。

纯场景 batch 最多使用 64 个 CPU 等待线程，使多机不会只等待相同的前八个已被 claim 的任务；实际 GPU 并发仍由节点 GPU 列表、NVML 和锁限制为最多八卡。策略评测 batch 仍最多八个线程。

启动前由主控按 PID/身份停止原 CPU keeper/controller（craft、early、hard），保留所有 GPU worker、训练和 register_eval。新入口复用原 runtime/attempts，自动接管存活 durable worker。不要同时运行新旧 CPU 调度。

```bash
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
EARLY=/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/scaleup_20261104_early_h20
/usr/bin/python3 -B -u "$E/eval/gpu_pool_20261104/h20_dispatch.py" \
  --supervise --host-key h20-4 \
  --early-models "$EARLY/DEPLOY_MODELS.json" \
  --hard-models "$EARLY/DEPLOY_MODELS.json"
```

H20-3（在其已有 namespace 内；不需要 checkpoint）：

```bash
/usr/bin/python3 -B -u "$E/eval/gpu_pool_20261104/h20_dispatch.py" \
  --supervise --host-key h20-3
```

H20-1/2 同样使用 `--supervise --host-key h20-1` 或 `h20-2`。机器校验分别匹配 `dsw-256308-`、`dsw-256309-`，不会在错误节点落任务。它们的 GPU 锁使用 `POOL/host_gpu_locks/{hostname}/gpuN.lock`，并仍要求实际显存不超过 256MB、无 compute process；不使用共享源码 E 下跨机器同名 gpuN.lock。H20-3 额外兼容其原本地 E 的两个锁目录；H20-4 保留原双锁。

Fleet 心跳接口：`/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/gpu_pool_20261104/nodes/{h20-1,h20-2,h20-3,h20-4}/CURRENT.json`。包含 `owner={pid,start_ticks}`、`utc`（每 15 秒）、`phase=RESIDENT`、`components` 子进程身份/退出码、`ready_s43`、`max_gpus`。`node.lock` 防重复。子 CPU 组件心跳过期 20 分钟可重启，最多恢复 3 次；不向 detached GPU worker 发信号。组件失败保留记录，独立组件继续。完成的有限 early/hard 批次不重复启动；craft 常驻等新已批准登记。

supervisor 自身重启时，先读上代 CURRENT.components，通过 PID/start_ticks 和完整入口/component/host-key 参数收养存活 CPU 子组件，不再重复启动、撞 queue.lock 或消耗恢复次数。收养事件保留在同目录 `adopted_components_*.json`。

每节点的 `nodes/{host-key}/PAUSE.json` 存在时，停止新 GPU 分配（含 craft 新作业），但继续维护心跳和收集结果，不杀正在运行的 worker。移走此文件后恢复新分配。每次 acquire 和 craft resources 都检查，不只在启动时检查。

所有新 pool runtime/log/claims 和 scene 产物在真实共享盘。early/hard 既有 runtime 继续使用原共享根。craft 沿用原 runtime/state/attempts 以保持既有 worker adoption；模型结果仍沿用已建立的共享落点，不新建本地结果目录。

部署文件：本目录 `h20_dispatch.py`、`scene_piece.py`；验证可附 `check_cpu.py`、`CPU_CHECK.json`。不传 cpu_checks fixture。

H20-4 依赖：已部署完整 `validation/scaleup_20261104/`、`eval/hard8_20261104/`；craft 的 `controller_r2.py`、`s43_priority_20261104.py`、runner/launcher/services/固定 panel snapshot；`training/scaleup_20261104/train_runner.py` 及其转发的 craft train_runner。

H20-1/2/3 场景依赖：`validation/scaleup_20261104/{early_eval_queue.py,generate_eval_scenes.py,prepare_eval.py,EVAL_PLAN.json}`；`eval/hard8_20261104/{runtime.py,generate.py,PLAN.json,EVAL_PLAN.json}`；`eval/craft_h20_20261101/s43_priority_20261104.py`；上述两个 train_runner；原 eae_run/step_annotate/step_captions/run_native、SIM 环境、RoboTwin clean/randomized 资产。无 policy 服务或模型 registry 依赖。

## 共享代码部署与不同 UID

新入口支持以下环境变量（必须在启动 Python 前设置，durable 子进程继承）：

- `FORE_POOL_SOURCE_E`：依赖代码 E 树；入口本身可以放在另一共享目录。
- `FORE_POOL_SHARED_ROOT`：共享数据根，默认 `/data/yandong.wang/workspace/fore/h20_shared_20261104`。四台必须设置为同一个根，才能共用候选 claim 和 progress。
- `FORE_POOL_SIM_PYTHON`：场景 Python；不设置时沿用 eae_launch.SIM。
- `FORE_POOL_LEGACY_E`：仅 H20-3 的旧本地 E 锁兼容路径，默认 A100 namespace 路径；空值表示此节点没有旧本地调度。不会把位于共享根内的 E 加为跨主机 GPU 锁。

例如入口在共享代码目录、依赖在保留 FORE 层级的共享镜像：

```bash
FORE_POOL_SOURCE_E=/data/yandong.wang/workspace/fore/h20_shared_20261104/code/fore/v2/runs/20261020_eae \
FORE_POOL_SHARED_ROOT=/data/yandong.wang/workspace/fore/h20_shared_20261104 \
FORE_POOL_SIM_PYTHON=/path/to/prepared/robotwin-sim/bin/python \
python3 -B -u /path/to/shared/h20_dispatch.py --supervise --host-key h20-1
```

除了上面的 E 内文件，冻结运行时仍按 FORE 相对路径定位以下依赖，不能只复制两个新入口：

- `fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/{run_native.py,physical_trace.py}`，及原 runtime 所需文件；其 `logs/` 要可写。
- `fore/v2/runs/20261010_v14_benchmarks/evaluation/20261013_padding20/runtime/` 的 evaluate/evaluate_with_video 及依赖；同一 `20261010_v14_benchmarks/recovery/20261011/eval_helpers/` 的专家 helper。
- `fore/benchmarks/RoboTwin2/`、其官方任务/assets/config；`fore/starvla`、`fore/benchmark_smoke/pylibs`，以及已有 SIM/cuRobo/CUDA 环境。
- E 内 `eval/{eae_launch.py,eae_run.py,step_annotate.py,step_captions.py}`。

最省事是复用环境部署方准备的 FORE 目录映射或只读链接，而不是另改冻结源码里的路径。`FORE_POOL_SOURCE_E` 只选择 source tree，不会声称自动移植所有第三方环境。

H20-1 的 UID1017 与其他节点 UID1016 不同。部署方须给这两个 UID 或共同组访问共享场景根、已有 task.lock、pool/scene_claims、host_gpu_locks、node runtime/cache 的权限；单独放开 nodes/h20-1 不够，因为它会接着写另一节点建立的 progress/cache。调度器不更改所有权、不修改全盘权限。

实际 NFS 不支持 ACL、两 UID 没有共同组时，仅已批准的共享输出协作目录使用 0777。`scene_piece.py` 在独立仿真进程中设置 `umask(0)`，使后续新建的场景 progress/cache/locks/results 可跨 UID 接力；不改变 CPU supervisor 的 umask。共同 `POOL/scene_claims/*.lock` 仅在锁 owner 是当前 UID 时 `fchmod(0666)`，非 owner 只打开使用。部署方先保证共同输出目录和既有输出可写；不对源码、checkpoint 或整个共享盘递归 chmod。

本地 CPU 检查：`python3 -B eval/gpu_pool_20261104/check_cpu.py`，10 项通过，无 GPU、无远程操作。

## 2026-11-04 物理输出目录切换

H20-3/4 新入口使用真实 NFS 目录 `/data/yandong.wang/workspace/fore/h20_shared_20261104`。兼容 helper 位于该根的 `validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh`，调用为 `bash helper h20-3|h20-4 COMMAND...`。它在外层打开真实目录 FD，在私有 namespace 先保留一个可达 bind，再挂旧 workspace、把 NFS bind 回同名规范目录，最后卸载临时 bind。没有目录软链；H20-4 实测 namespace 内外 device/inode 均为 `116/26306966291`，findmnt 指向 NFS。

此次仅复制 early/hard 的 33 个小文件，共 8,600,674 字节，用于延续 registry/runtime/cache；旧文件全部保留。已有几百 GB 数据、checkpoint 和训练继续从旧共享路径读取，没有重复搬运，也没有重启训练。新 node、场景及输出写规范物理根；craft 已运行的历史评测继续沿用原路径。新目录权限不从旧目录 copystat 恢复，保留跨 UID 协作所需写权限。

15:37Z 两台新 CPU 调度已启动并持续心跳：H20-3 supervisor `2427514`、scene `2428461`；H20-4 supervisor `4023929`，craft/early/hard 为 `4024397/4024398/4024429`。进程身份和日志以各 node 的 STARTED/CURRENT 文件为准，不将此处 PID 当作以后操作依据。
