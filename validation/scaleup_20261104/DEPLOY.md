# 新扩面批次（2026-11-04，用户已批准）

最终采用父任务选定规模，取代早先inventory中先做main_rest的建议：

- 标准 E1：50任务×20全新场景=1000/model。
- E0：16个扩CF训练任务+8个无CF训练任务，各20场，共480场/model，每场两个noise重复。重复不增加独立场景数。
- 变体：六任务×20全新场景×原手/换手=240/model；原/换手专家参考和三列结果都保留。
- 核心比较：新的扩大数据普通FM vs 简单瓶颈，两者同数据/初始化/预算。旧FM42/瓶颈42只做新场景预备验证，ctrl作为变体参考。s43继续，不阻塞准备。

`EVAL_PLAN.json`已经冻结的是**候选seed计划**，不是已经生成的1000个合格场景。610000000起、每任务独立100000范围，训练保留2000000–2000049。模型检查点登记在`MODEL_REGISTRY.json`；新训两条尚未产生checkpoint，空字段保持空，不伪称已准备好。

## 专家流水线

```bash
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
P="$E/validation/scaleup_20261104"
# A100用P下；H20必须用共享盘以下路径
SCENES=/data/yandong_claude_xfer/fore_eae/scaleup_20261104/fresh_scenes
python3 "$P/generate_eval_scenes.py" task --root "$SCENES" --task beat_block_hammer --gpu 0
# 上一条只由调度器在分配空闲卡后执行；50任务可分配给不同卡，每卡一个专家。
python3 "$P/generate_eval_scenes.py" freeze --root "$SCENES"
```

一次原任务专家成功，同时保存scene seed/language、steps、动作路径和E0 expert.pkl。新场景无需再为每个模型规划一次。失败场景及技术错误保留；技术失败同候选最多3次，任务级失败不能让其他task停掉。生成器本身不管全局队列，父调度器负责任务分配和重试。只做原任务专家合格筛选；换手可行性在变体专家中额外报告，不因某模型失败而剔除场景。

`freeze`生成1000场panel、固定expert manifest、240条变体cases和SUPPORT_COVERAGE。24任务的E0部分只有已支持动词才给跟随率，其他动词覆盖缺口单列。当前motion judge只认识press→raise、raise→press、hover→grasp、grasp→push、release→close；扩面不偷偷把其余新动词当失败。

## E0/E1可调度入口

```bash
python3 "$P/prepare_eval.py" jobs --scene-root "$SCENES" \
  --output /data/yandong_claude_xfer/fore_eae/scaleup_20261104/preliminary \
  --select fm42,bottleneck42 --label preliminary --machine h20-4
python3 "$P/launch_eval.py" --job '<生成的jobs/某job.json>' --gpu 0 --plan
# 分配空闲GPU后去掉--plan，单任务单GPU。
```

新launcher只用现有eae_launch/step_eval/eae_run的代码，通过每job文件视图重定向结果到共享盘；不修改这些源文件。FM和瓶颈都使用同一冻结openpi snapshot的isolated server。每task单独job，因此单task技术失败不阻塞其它task。每job端口段独立；重复运行复用同一spec，不覆盖既有结果。

H20部署时需要将MODEL_REGISTRY复制成独立文件并把checkpoint改为真实共享路径；训练完成后新模型另加该部署登记，`--models`可指定它。不要修改冻结的源注册表，也不要把A100路径存在误当成H20文件已到齐。

## 连续变体

```bash
python3 "$P/variant_prepare.py" --scene-root "$SCENES" \
 --output /data/yandong_claude_xfer/fore_eae/scaleup_20261104/variant_manifest.json \
 --select ctrl42,fm42,bottleneck42 --label preliminary --machine h20-4
# 以下是SIM Python执行的worker，由调度器配置sim环境/GPU；policy需先启动相应服务器。
"$SIM" "$P/variant_worker.py" --manifest '<variant_manifest.json>' \
 --output-root /data/yandong_claude_xfer/fore_eae/scaleup_20261104/variant_run \
 --phase expert --model expert
"$SIM" "$P/variant_worker.py" --manifest '<variant_manifest.json>' \
 --output-root /data/yandong_claude_xfer/fore_eae/scaleup_20261104/variant_run \
 --phase policy --model bottleneck42 --port '<server_port>'
```

新包装复用原r4的完整执行和r3判定，但替换输出namespace；实际结果位于`<output-root>/validation/craft_variant_r4_20261101/<model>/`。这个旧目录后缀只是复用worker的相对布局，外层路径是新的共享campaign，绝不会写到旧campaign。原r4的PENDING_DEV_SELECTION门槛不再沿用；本轮授权来自用户扩面要求，方法已变为FM-only主线。

## 还未发生的事

本次只完成CPU准备/检查，没有启动GPU、没有远端访问。专家1000场尚未生成、扩面policy尚未执行；旧s42在新场景上需要实际单场技术试跑后开始批量。原始评测判据未改，不能把CPU检查报告当GPU技术通过。

## 新任务的标定和可行性不能沿用dev8

`e0_v11.py`原本把B0校准和CF专家run写死为dev8。本批使用新的`analyze_e0.py`显式注入独立路径，原判据源文件不改：

1. 用`MODEL_REGISTRY_CALIBRATION.json`里的B0做**24任务事实step-only**，只取成功单帧grasp的距离p90，与原定义相同。`prepare_eval.py jobs --select b0_calibration --models .../MODEL_REGISTRY_CALIBRATION.json ...`会生成24个标定job，不生成其E1或CF条件。把24task输出通过新只读symlink视图汇到`<calibration-root>/<task>/episode*/`后用于分析。新task没有成功grasp时p90保持缺失，该task的grasp_like不计入分母；不能从旧task借阈值，也不能填0。
2. 用`cf_feasibility_worker.py --scene-root "$SCENES" --output '<cf-root>' --task '<task>'`（SIM环境，调度器分配卡）给24task逐行做true/arm/object专家反事实。它先复制和策略完全相同的新expert.pkl，再复用cf_expert。失败、预条件、unsupported、unchecked、error均保留，**不换seed直到专家成功**。此处数据评测专用，不能入训练。
3. 原cf_expert只支持arm/object，不提供motion专家可行性；原motion judge仅五个动词对。motion报告仍按这五对逐对给出，未覆盖动词和未测motion专家可行性必须明示，不能借用arm/object的专家可行性标签。
4. 运行`analyze_e0.py --jobs '<JOBS.json>' --models expanded_fm,expanded_bottleneck --replicate 0 --cf-root '<cf-root>' --calibration-root '<calibration-root>' --output '<new-report-dir>'`。rep1另外输出到新目录；共同场景才配对，重复noise不当作额外独立场景。新p90缺失/CF专家missing时原函数本来就返回None/omitted，包装保留这一语义。

这是让扩面读数成立的测量依赖，不影响扩大训练启动。E1和连续变体可以先出结果，不等待所有E0标定结束。

## 大规模训练checkpoint接口

新匹配训练注册表：`MODEL_REGISTRY_SCALEUP.json`，名称`scaleup_20261104_plain_s42/9000`和`scaleup_20261104_bottleneck_s42/9000`，实际总10000步（各自S1 1000+main9000）。新模型service为`scale`，launcher自动转`training/scaleup_20261104/serve_scale.py --interface raw_prefix|bottleneck`；旧plain/craft模型仍使用已验证的isolated server。

生成最终主比较jobs时指定`--models MODEL_REGISTRY_SCALEUP.json --select expanded_fm,expanded_bottleneck`。训练未完成的模型目前只有预期路径和NOT_YET_TRAINED状态，不能将其写成已经有行为结果。
