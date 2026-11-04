# 旧模型提前 E0：H20-4 有限队列

本队列只使用 H20-4 (`dsw-256313-7c5577578f-l44qk`) 当前空闲卡，至多两张。先生成 `cf_unseen_tasks8`，再生成新增 CF 八任务，每任务仍为原 `EVAL_PLAN.json` 的前 20 个专家合格场景，不改种子或场景筛选。随后评 ctrl42、fm42、bottleneck42，各两次噪声；B0 factual-step 校准及 arm/object 专家可行性同场景生成，无 E1，无 expanded 模型训练依赖。

实际新增输出根固定在真正共享盘：

```
/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20
```

源代码可放在 E 镜像。所有场景、报告、日志、controller 状态和编译/运行缓存都放上述共享根；既有 checkpoint 只读复用，队列不会下载 checkpoint。`early_launch_eval.py` 仅在新进程内重定向成熟 launcher 的 cache 路径，不改四个原评测文件。

部署须同步的新增/更新文件（相对于 E）：

```
validation/scaleup_20261104/early_eval_queue.py
validation/scaleup_20261104/early_launch_eval.py
validation/scaleup_20261104/generate_eval_scenes.py
validation/scaleup_20261104/prepare_eval.py
validation/scaleup_20261104/launch_eval.py
validation/scaleup_20261104/cf_feasibility_worker.py
validation/scaleup_20261104/EVAL_PLAN.json
validation/scaleup_20261104/analyze_e0.py
validation/scaleup_20261104/e0_cohorts.py
validation/scaleup_20261104/report_e0_support.py
validation/scaleup_20261104/MODEL_EXPOSURE_20261104.json
training/scaleup_20261104/train_runner.py
training/craft_20261031/train_runner.py
```

既有依赖：`eval/eae_launch.py`、`eae_run.py`、`step_eval.py`、`step_artifacts.py`、`step_annotate.py`、`step_captions.py`、`cf_expert.py`、`cf_expert_report.py`、`e0_v11.py`、`eval/craft_h20_20261101/` 的固定面板复制模块和 FM/CRAFT isolated 服务及其冻结 openpi snapshot、CRAFT 模型/训练配置、官方 RoboTwin helper 环境。这些均复用已通过 H20 评测的版本。

部署时新建共享根下的 `DEPLOY_MODELS.json`，合并现有 `MODEL_REGISTRY.json` 中 ctrl42/fm42/bottleneck42 三项，以及 `MODEL_REGISTRY_CALIBRATION.json` 的 b0_calibration。四个 checkpoint 的 `params/_METADATA` 和 `assets` 应在 H20 可读；其中模型路径可以继续指向已传完的只读 E 镜像。`OPENPI_DATA_HOME` 为新共享根的 `cache/openpi`：把原来已缓存的 tokenizer 等小型资产复制到这里，避免初始化重复访问外网；HF/JAX/CUDA 新缓存也在该根。

无副作用计划：

```bash
/usr/bin/python3 -B "$E/validation/scaleup_20261104/early_eval_queue.py"
```

部署后，在 H20-4 的已有 a100ns 环境中启动（外层日志也写共享根）：

```bash
EARLY=/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20
nohup /usr/bin/python3 -u -B "$E/validation/scaleup_20261104/early_eval_queue.py" \
  --supervise --root "$EARLY" --models "$EARLY/DEPLOY_MODELS.json" \
  > "$EARLY/supervisor.log" 2>&1 < /dev/null &
```

每次分配先取得 E/validation/gpuN.lock 和 recovery_20261026/gpuN.lock，再核实 GPU 显存 ≤256 MB 且没有 compute process。SIM-only 作业设置物理 GPU；policy launcher 不预映射 CUDA_VISIBLE_DEVICES，由原 launcher 统一按物理编号选择。已注册的 s43 确认批有待启动项时，本队列不领取新卡；s43 训练完成但还在等待评测注册的间隙也让行。已启动作业自然跑完，最多占两张卡，不杀任何既有任务。

每项初次运行后最多三次环境重试，保留每个 attempt。非环境失败或重试耗尽后继续其它独立任务；失败任务不混入已冻结的成功场景面板，`SCENE_STATUS.json` 明确列缺失任务。控制器复用已有 durable runner，重启时接管已存在进程，避免重开。报告及覆盖统计用 SIM Python 在 CPU 执行，避免 /usr/bin/python3 缺 NumPy。

查看 `runtime/CURRENT.json`、`runtime/SUPERVISOR.json`、`SCENE_STATUS.json`、`reports/candidate_support/`、`reports/e0_r0/` 和 `reports/e0_r1/`。报告组别沿用新分析器；噪声重复不当作额外独立场景。实际 CPU 检查结果见 `EARLY_EVAL_CPU_CHECKS.json`。
