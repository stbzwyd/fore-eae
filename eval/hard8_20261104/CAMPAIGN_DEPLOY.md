# Hard dev8 队列与报告入口

2026-11-05 增量：已批准加入瓶颈s43，沿用原hard场景、机器、批次和噪声重复，不新增场景、不重跑FM42或瓶颈42。新增 `MODEL_REGISTRY_BN43_20261105.json` 只引用已存在的H20共享权重；`append_bn43.py` 从冻结的瓶颈42作业复制出s43独立作业，输出在 `bn43_20261105/`。原 `MODEL_REGISTRY.json`、`paired/JOBS.json` 和旧报告不覆盖。

三模型合并索引为 `paired_with_bn43_20261105/JOBS.json`，仅引用原两模型的作业路径。新报告用 `report.py --include-bn43` 写到 `reports/with_bn43_20261105/`；E0两次噪声分别报，E1按三模型共同有效场景配对，缺失场景单列。各模型标准E1期望仍为160场。当前实体输出根为 `/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/hard8_20261104_h20/`；下面旧部署说明中的旧共享落点只作历史记录。

已终态的旧hard队列也可只运行新增部分：`h20_dispatch.py` 检测sidecar且新增 `ALL_TERMINAL.json` 尚未产生时恢复CPU控制器，`Campaign.run()`直接进入s43增量，不重复生成场景或分配旧baseline。所有新增GPU分配继续经过原空卡锁与优先级检查。终态标记出现后不再重复派发；准备失败保留失败记录，不循环生成新attempt。

本次部署除改过的 `campaign_queue.py`、`prepare.py`、`report.py` 外还需 `append_bn43.py`、`MODEL_REGISTRY_BN43_20261105.json` 与新的 `eval/gpu_pool_20261104/h20_dispatch.py`。CPU核验为 `check_queue_cpu.py`，覆盖原任务不变、三模型共同交集、已完成队列仅接新增工作。

入口名为 `campaign_queue.py`，避免 `queue.py` 遮蔽 Python 标准库。默认执行只打印计划，不启动 GPU。

计划：官方 `demo_randomized`，原 dev8，每任务 20 个新专家合格场景（160 场）；FM42 与瓶颈42各 E0 rep0/rep1、E1 rep0。B0 step 校准和 arm/object 专家可行性也从本批 hard 场景生成，不复用 clean cache。E0 两次噪声分别报告，不当作独立训练 seed 或把 160 场变成 320 独立场景。

优先级：s43 九项必须全部达到终态；之后旧 unseen16 优先使用两张卡。当它确实有两张卡上的活 GPU durable jobs，hard 可以使用其它空卡（至多两张）；旧 unseen16 已达终态也放行。只看真实 `STARTED.json`、`EXIT.json`、runner start ticks 或存活 trainer 的原进程组，不把 CPU controller 的 RUNNING 算占卡。每次新 hard 分配、包括等卡循环中，都重查此门槛。已有 hard 作业不抢占、不杀进程。

继承原 early Campaign 的两卡线程池、GPU 双锁、显存≤256 MB 且无 compute process 检查、durable runner、最多三次环境重试。所有新 runtime、结果、场景、临时文件和缓存位于真正共享盘：

```
/data/yandong_claude_xfer/fore_eae/validation/hard8_20261104_h20/
```

部署本目录：

```
campaign_queue.py
launch_eval.py
report.py
check_queue_cpu.py
runtime.py
generate.py
prepare.py
worker.py
cf_feasibility_worker.py
PLAN.json
EVAL_PLAN.json
MODEL_REGISTRY.json
ASSET_INVENTORY.json
```

复用已部署依赖：

- `validation/scaleup_20261104/` 的 early_eval_queue.py、launch_eval.py、generate_eval_scenes.py、prepare_eval.py、cf_feasibility_worker.py、analyze_e0.py、e0_cohorts.py、report_e0_support.py、MODEL_EXPOSURE_20261104.json、TRAIN_DATA_MANIFEST.json；
- `eval/craft_h20_20261101/s43_priority_20261104.py` 及原隔离 FM/CRAFT 服务、固定面板复制代码和 snapshot；
- `training/scaleup_20261104/train_runner.py` 和其复用的 craft_20261031/train_runner.py；
- 原 eae_launch.py/eae_run.py/step_eval.py、SIM 环境、官方 RoboTwin demo_randomized 资产。不要覆盖 H20 的 cuRobo .so。

新 launcher 在共享输出下创建 `.hard_sources/`：`eae_run.py`、`step_eval.py` 都指向新 `worker.py`，后者按 spec 调用原 E1/E0，并先安装 hard runtime。policy 服务仍指向原 isolated 服务；成熟 launcher 通过唯一模块名从 scaleup 路径加载，避免同名 launcher 递归导入。实际 hard 设置写入每个 worker 的 runtime receipt。

本轮 queue/report CPU 检查：

```bash
"$SIM" -B "$E/eval/hard8_20261104/check_queue_cpu.py"
/usr/bin/python3 -B "$E/eval/hard8_20261104/campaign_queue.py"
```

部署后可复用 early 的四模型 registry（hard 只读取 FM42、bottleneck42、B0），无需重传 checkpoint：

```bash
HARD=/data/yandong_claude_xfer/fore_eae/validation/hard8_20261104_h20
EARLY=/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20
mkdir -p "$HARD"
nohup /usr/bin/python3 -u -B "$E/eval/hard8_20261104/campaign_queue.py" \
  --supervise --root "$HARD" --models "$EARLY/DEPLOY_MODELS.json" \
  > "$HARD/supervisor_$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

启动前将已缓存的 tokenizer 小资产复制到 `$HARD/cache/openpi` 或为它建立指向真实共享只读资产的兼容链接；checkpoint 仍只读复用。源在 E 镜像，输出和新 cache 在共享盘。上述命令需在 H20-4 既有 namespace 中运行，本目录不自行登录 SSH。

报告：`reports/e0_r0/`、`reports/e0_r1/` 保持原 E0 判据和配对统计，另有 hard_dev8、逐任务和实际 CF 曝光分组；`reports/e1/` 给标准整任务、逐任务及配对差异，期望始终为每模型160场，技术失败/缺失单列。汇总包含换手、换物体、grasp→push、其余动作（另逐动词）、原步骤和整任务。这里是原任务的新 hard 场景，不声明为新任务 CF-unseen16。
