# 大规模评测清点与第一批部署范围（2026-11-04）

**后续决策已扩大到全新50任务1000场标准评测、24任务480场E0×2noise、6任务240场变体。最终部署以`EVAL_PLAN.json`及`DEPLOY.md`为准；本文第4节保留的是当时可用资产和先用main_rest的备选建议，不是当前执行规模。**

本次仅在 A100 本地读文件，未访问远端、未启动 GPU、未改受保护脚本。用户已批准训练与评测均扩面；s43 不作为扩面准备的前置条件。主比较固定为 **匹配普通 FM 与 32+32 query、FM-only 主方法**，ctrl 作为已有参考，不再铺探索消融。

## 1. 可直接复用的资产

| 资产 | 本地核对结果 | 使用边界 |
|---|---|---|
| 官方标准整任务清单 | `../20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_eval_contract.json`：50任务，每任务20场，共1000场 | 可做50任务标准成功率；它是历史官方清单，不是新冻结未看过测试集 |
| 扩展标准场景 | `eval/scene_manifest_20261029_100pt/MANIFEST.json` 已 FROZEN_COMPLETE：8任务×100场，旧160+新增640 | 原20、screen2 20–39、main_rest 40–99；新增场景种子30000000起，与当时训练/评测清单无重合，按专家成功选场而非策略表现 |
| main_rest 尾部 | `REST480_PLAN.json`：8任务×60场，八个 `...rest60_<task>` 分片；本地结果目录均不存在，原整批结果目录也不存在 | **当前最容易启用的480场扩面**。这只能证明本地没有结果；最终冻结为新test前查共享盘结果索引是否运行过，不必为此重造场景 |
| E0固定专家缓存 | `eval/e0_expert_panel_20261031_v1`：8任务×20场，160个expert.pkl、740个步骤；SHA固定 | 只覆盖episode0–19；不能给新任务/新场景套用旧专家路径 |
| 步骤字幕/动作注释 | `eval/step_annotations/clean50/captions.json`：50任务×50训练episode，12374段；dev8为400episode、1850段 | 是训练示范注释覆盖，不等于50任务已有评测起点；`captions_all50_draft.json`同为2500/12374，不能因文件存在就宣布评测已验证 |
| 连续变体执行器 | `eval/variant_expand_20261031/craft_worker_r4.py`复用controller/goal_r3 | 六个单臂完整任务，从任务初态连续执行；无中间专家回放，分别统计任务目标、指定手、二者联合 |

E0旧dev/test约定是episode奇数dev、偶数test；必须沿用旧标签报告历史结果。**original160、旧dev8甚至其偶数子集都被多轮模型分析使用过，不能称全新的确认集。** screen2也已用于选择。新的扩面应以未看过的main_rest或新生成清单承接，而不是重新命名旧场景。

## 2. 模型确实在本地可用

共同前缀 `checkpoints/pi05_aloha_full_base/`。以下均找到params元数据和assets，FM-only亦找到完成checkpoint元数据：

| 模型 | 路径尾部 | 服务 |
|---|---|---|
| ctrl s42 | `s3B_ctrl_5k_g8/5000` | plain |
| ctrl s43 | `g4_ctrl_s43/5000` | plain |
| FM s42 | `motiona100_20261027_v2_push_s42/5000` | plain |
| FM s43 | `motiona100_20261027_v2_push_s43/5000` | plain |
| 简单瓶颈 s42 | `craft_20261101_obj14_fmonly_s42/4000` | craft |

远端是否已同步未在本次任务核查。H20新campaign实际输出/权重须落共享 `/data/yandong_claude_xfer/fore_eae/`，不能仅凭命名空间中的`/data/yandong.wang/workspace`断言已共享。

## 3. 变体r4目前只是模板，不能原样启动

`craft_manifest_r4.json`目前 `dev_selection_status=PENDING`；`craft_selected`为占位符，`craft_fmonly`错误指向不存在的旧名 `craft_20261031_fmonly_s42/9000`。它实际复制r3的**6任务×10场×原手/换手=120回合/模型**，不是6×20新场景。r4 campaign硬编码BASE/manifest、串行逐模型，且存在旧dev PASS断言。应另建扩面manifest和campaign入口，保留旧文件和旧失败证据，不为通过门槛伪填旧字段。

支持任务：beat_block_hammer、click_alarmclock、click_bell、move_can_pot、move_pillbottle_pad、move_stapler_pad。handover和ranking未支持整任务单一换手定义，不能混作失败分母。六任务外扩展需增controller和目标语义，先不阻塞这六个。

原/换手都跑专家，报告每任务三列：`original_goal_success`、`requested_arm_key_actions`、`constrained_success`。原生click目标绑定物体侧默认手，r3已修成实际闭合手指接触按钮的语义目标；保留native_goal作为诊断。专家是观测到的primitive可行性参考，不是数学上限。固定全体和专家可行子集分别报告，unknown/技术失败单列。

## 4. 第一批扩大评测（可马上准备，不等s43）

### A. 原8任务的新场景与连续变体，最短主结果路径

1. **标准整任务：main_rest480场/模型**，FM42、瓶颈42同机同批；s43到齐后加入同一场景定义的seed43比较。报告8任务分项与宏平均，不与旧160直接拼作同一批成败率。
2. **变体整任务：六任务×20个main_rest场景×原手/换手=240回合/模型**。先取各task episode40–59，复用该清单的seed/language；先生成对应默认手/请求手定义并跑两种专家，再跑ctrl42、FM42、瓶颈42。每模型120原手、120换手，三个成功字段独立给出。结果是证明细粒度能力能否完成任务的主面板。
3. **E0：相同8任务新场景的第一批20场/任务**。先为40–59建立新的expert.pkl固定缓存，所有模型复用；保留原步骤、换手、换物体、逐动作及“做新动作/照旧/两者皆非”。历史旧E0继续保留，不能把新缓存和旧起点混算。若预算紧，优先连续变体，不再重复旧E0噪声。

### B. 扩到50任务，和A并行准备

- 标准整任务可先用已有50×20官方contract做**历史基准扩任务**：8个熟悉任务与42个扩展任务分别报，这不是“新训练任务泛化”——base FM原本已见这些任务，新增CF是否覆盖另看数据manifest。
- 需要真正未使用test时，从现有`scene_manifest_20261029_100pt/generate.py`派生新文件，按50任务每任务20个新专家合格场景建立1000场清单，排除本次扩大训练的seed。不要复用`build_panels.py`默认200000；它是训练默认种子，且launcher会把所有任务同时并发到同一GPU，不能裸用`--tasks @all50`。
- all50 E0先做**支持清单**：原始annotation存在只是起点；每任务新专家日志→step_captions→评分器可判定动词/actor绑定→固定expert缓存。可判定任务进入面板，不支持项单列覆盖缺口，不计失败或伪造0%。同一套动作定义适配可批量完成，不要求先50任务全过才开已支持任务。

A与B是同一主方法的场景/任务扩面，不是新的方法消融。新增大规模训练完成后，在同一冻结清单上测新的匹配FM和主方法，两边数据/预算一致；旧FM42只作历史参考。

## 5. 可复用命令与最低工程缺口

A100现有适配入口（需要新建job JSON；这里只给命令，不启动）：

```bash
E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
"$JAX" "$E/eval/craft_launch_20261031.py" \
  --job "$E/validation/scaleup_20261104/jobs/<job>.json" --gpus <空闲GPU> --sims-per-gpu 1
```

job需含`kind=e1/e0, service=plain/craft, checkpoint, batch_id, name, out, tasks, episodes, replicate, port_base, scene_panel`；E0另需`expert_panel`的root/manifest/SHA。示例形状可直接复用`eval/a100_eval_20261030/manifest.frozen.json`，新名字/新结果路径，不接旧队列重复任务。现有A100入口限定主机A100-3、GPU0–6；训练占卡时不能绕过它。H20入口为`eval/craft_h20_20261101/launch_h204_r2.py`（相同`--job/--gpus`，另需本地checkpoint_receipt），应新建共享落点适配，勿修改旧入口。

E0准备不能只把episodes从19改为59：strict panel明确检查每一个task/episode和cache SHA，缺项会失败，这是实际依赖，不是研究门槛。新cache可以用新的专家准备器生成，一次生成供全部模型。

r4最小改动是**新文件**参数化manifest/base/models，模型只有ctrl/FM/瓶颈三类；复用当前controller和goal_r3。需要的新字段：新场景seed/language/default_arm、指定手、模型正确路径、共享输出路径。当前r4仍带旧完整CRAFT筛选语义，应删去新入口中无关的旧PASS条件，显式记录本次用户扩面授权。

## 6. 本轮结论

已具备480个现成扩面标准场景、50任务标准contract、六任务连续变体执行器、三个主比较checkpoint。最快交付是先跑**新场景标准执行+六任务变体联合成功**，同时扩50任务专家/注释支持；无需等待第二种子，也无需再开结构消融。缺口主要是新campaign清单、r4模板路径修正及新E0专家缓存，不是重新发明评测。
