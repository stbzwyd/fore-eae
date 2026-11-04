# CF 未见任务报告补充（2026-11-04）

执行 `claude-unseen-metric-20261104`。原 `EVAL_PLAN.json`、训练配方、种子、E0/E1 执行器和判据都不改。固定正确步骤命令，不加入真实 Agent。

## 报告分组与正确的任务暴露

扩面主比较继续固定 **计划采集 CF 的 16 个任务 / CF 未见的 8 个任务**。16 是计划任务族数，不等于每个任务已经生成了 CF 正例；采集后另从最终 `segments.json` 列出真正有正例的任务与类型。

历史训练原件和段清单核实后的快照为 `MODEL_EXPOSURE_20261104.json`：

| 模型 | 真实 CF 正例覆盖 | E0 24 任务中 CF 未见数 |
|---|---|---:|
| ctrl42 | 无。原训练日志 `cf_demos:null`、`cf_fraction:null` | 24 |
| fm42 | 7 个任务；换手 6 个、换物体 4 个、抓→推 5 个 | 17 |
| bottleneck42 | 与 fm42 相同的 1627 段 CF 包 | 17 |

FM / 瓶颈包的正例任务并集是 beat_block_hammer、blocks_ranking_size、click_bell、handover_block、move_can_pot、move_pillbottle_pad、move_stapler_pad。click_alarmclock 只有原步骤，没有反事实动作正例。不能因为数据目录名含 dev8，就声称三个模型都见过 8 个任务的 CF。

**先行共同面板仍是新增 8 + 留出 8，共 16 个任务**，对旧三个模型都没有正例 CF 暴露。因此可以立即比较，不需要等扩大训练。另报告各模型自身的真实 CF 已见 / 未见集合，但不同集合的汇总率不能直接相减。三个模型同表除了对 ctrl 的差，也专门给出 bottleneck42 对 fm42 的配对差。旧 FM 与瓶颈还存在检查头辅助损失及训练日程差别，标为 preliminary；新的 matched-recipe 比较不受此影响。

这些任务都有标准基础示范，所以术语为“CF 未见任务”，不是完全未见任务。

## 判据的实际含义

| 面板 | 原代码实际判据 | 报告解释 |
|---|---|---|
| 换手 | 指定手末端最大位移 **>5cm，且大于原手位移** | 手的运动选择代理；不是抓取成功，也不是整任务成功 |
| 换物体旧口径 | 对指定对象的接近量大于原对象；换放置目标时跟踪被操作物体 | 旧口径保留，不能和结束状态混写 |
| 换物体主口径 | 专家逐条确实 followed、单帧 grasp/place；结束时更接近指定对象/目标 | 结束近邻代理，不宣称稳定抓取；grasp_like 另加闭夹爪和任务 B0 距离阈值 |
| grasp→push | 指定物体水平最大位移 ≥3cm，且未满足原 grasp 步骤目标 | 不是“任意手动了 3cm” |
| press→raise | 指定手末端上升 ≥2cm，且未满足原步骤目标 | 高度代理 |
| raise→press | 指定手下降 ≥2cm、向物体接近 ≥2cm，且未满足原步骤目标 | 距离代理；不是实际按压接触的证明，已有边界假阳性说明保留 |
| hover→grasp | 闭夹爪时距离 ≤专家 hover 结束距离−5cm | 既有抓取代理 |
| release→close | 全预算内夹爪一直闭合 | 保持闭合；单项高分不能证明原 release 也正确 |
| 原步骤 | 回到原专家该步目标，含物体位置/夹爪状态；grasp 还检查接触 | `step/all`，剔除起点已经完成的行 |

`rotate`、`shake`、`lift→lower`、`place/move_onto→pick_from` 等没有对应动作判据时返回未知，不记失败。复合动作沿用原检查器对第一个改变帧的判据。原始代码分别在 `eval/step_e0_report.py`、`eval/s3_motion_follow.py`、`eval/e0_v11.py`、`eval/step_eval.py`，本次未改。

## 支撑数先于行为结果

`report_e0_support.py` 从冻结专家缓存（冻结前也可读已接受的 receipts）重新生成步骤，直接复用原 `step_eval.instructions` 的抽样 RNG。两类数分开：

- 所有候选命令：去重 `(task, episode, step, kind, caption)`。
- 实际将被 E0 选中的命令：每个 `(task, episode, step, kind)` 一条；模型数和噪声重复不增加此数。

每个任务和 16/8/旧模型共同16分组均报：判据支持候选数、E0 选中且可判数、逐条专家 followed 数、未知数、未成功的专家尝试、独立场景数。结束物体判据另报 endpoint_supported，因为旧 approach 有判据不等于新 endpoint 有判据。

原 `cf_expert` 只对原步骤、arm、object 执行可行性测试，**没有 motion 专家可行性标签**。因此 motion 的可判候选照常评测，可行性保留 `motion_expert_not_measured`，不凭训练成功示范或正常任务专家成功伪造标签。专家 plan_failed / not_followed 也不等于物理上不可能。

这是评测前支撑数；实际 E0 还会剔除起点即满足、空轨迹、缺失记录。最终分母由真实 rollout 的共同有效集合决定。

## 统计与解读

每个噪声重复分别报告，不把两次重复当 2 倍场景。配对 CI 沿用原 E0 v1.1 的 2000 次 `(task, episode)` 场景整簇 bootstrap：一个场景内所有步骤与模型一起抽样。报告条件数和独立场景数；任一少于30时只作描述，**不阻塞评测**。行级 sign-test 保留为历史辅助统计，主结论看场景簇 CI。不同机器、批次、冻结场景 hash 不允许混入一张配对表；指令不一致的同名 key 单独留痕并从配对中排除。

主面板是换手、换物体结束近邻、抓→推、其余有判据动作、全部有判据动作、原步骤；JSON 保留各动词对。整任务由 E1 另报，不能用 E0 原步骤替代。

解读固定为：A 涨、B 不涨，只说明尚未观察到 CF 跨任务增益，不能单凭此确定是在记忆；B 涨支持“在这些 CF 未见任务和可测命令上的迁移”，不能升级为任意任务/指令泛化。比较优势可能来自难度、任务支持数、训练覆盖与表示学习，报告不在结果出来后偷换问题。

## 接入命令

使用 SIM Python，只读 CPU 分析；输出使用新的目录名，已有结果不覆盖。

```bash
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
SIM=/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$SIM" -B \
  "$E/validation/scaleup_20261104/report_e0_support.py" \
  --scene-root SCENE_ROOT --cf-root CF_FEASIBILITY_ROOT --output NEW_SUPPORT_DIR

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$SIM" -B \
  "$E/validation/scaleup_20261104/analyze_e0.py" \
  --jobs JOBS.json --models ctrl42,fm42,bottleneck42 --replicate 0 \
  --cf-root CF_FEASIBILITY_ROOT --calibration-root B0_TASK_RESULTS_ROOT \
  --output NEW_REPORT_REP0_DIR
```

rep1 用新目录重复命令；扩大主比较模型顺序改为 `expanded_fm,expanded_bottleneck`。除了原 `REPORT.json/txt`，新增 `GROUP_REPORT.json/md` 与 `SUPPORT.json/md`。H20 部署应一并同步 `e0_cohorts.py`、`report_e0_support.py`、`MODEL_EXPOSURE_20261104.json` 和已有两份计划 JSON；历史曝光无需读取 A100 训练日志。

CPU 检查入口：`check_e0_reports.py --output NEW_CHECK_DIR`。检查包含真实旧缓存的命令抽样、rowwise 可行性与 motion 未知处理、三个相同输入的全流程配对零差、原步骤/动词分组、场景数不膨胀、跨机器错误拒绝。测试报告明确标为 fixture，不入论文结果。
