# IOQ 决策与现有实现对照（2026-11-09）

对照G4 marker `claude-ioq-arm-20261109` 与已实现 `training/textquery_20261109/`。结论：核心结构与配方一致，不另写模型；把现有一格按新名字、开发集与优先级接入。

| 项目 | G4要求 | 已有实现/处理 |
|---|---|---|
| 命令只看文字 | 编码时隔离图像，不能裁已融合KV | fresh文本前向不接image/state，符合 |
| 去掉prompt数值状态 | state只留状态路 | 原SentencePiece source-offset mask剔除state，符合 |
| 状态路与action | 保留32 state query，action读64KV | 状态KV和action位置与旧bn逐位一致，符合 |
| 训练 | B0、S11000→重置优化器→main9000、small8、s42、batch64、CF.25、FM-only | 相同，query仍B0 embedding均值+seed42 std.02，无额外loss |
| 位置 | 未明确文字路位置细节 | 文字路紧凑位置，不把原state/图像长度漏回；状态与action位置保持。此必要差异已记录 |
| 实验名 | ioq_20261109_bn32_s42 | 原实现名textquery_*仅CPU准备，无训练；统一为ioq，不产生第二条臂 |
| 开发/报告 | added8两轮选型，held8最后一轮报告 | 采纳，补同步数P9000/bn9000 added8；已有相同完整结果先复用 |
| 排期 | 下一组4真空卡先IOQ，再B bn43 | 接入持久候卡；在跑A/B不动，A100大点资源保留 |
| C/D | 文末仍列C→D | 先前用户已要求暂停，保持暂停，不因模板末尾出现名称自动恢复 |

## 三处研究表述更正

1. 涨分支持“把命令与场景分开输入这一设计”，不能写“漏掉的就是画面”。实际命令路同时去掉图像、数值状态和模板token，并改变该路坐标；动作专家仍从state路看到画面。push下降也只说明此设计有代价，不能直接证明动词必须在前端看图。先不据一次结果自动开动词/手/物体多分支。
2. 换物体明显下降是需要保留的代价，不一票抹掉局部换手/推收益，也不能提前豁免为“不算失败”或断言“绑定容量不够”。core与对应冻结场景逐场配对，沿既有保持尺度解读，不能少一两场就定性为能力交换。本轮不新增统计门槛阻挡开训。
3. 小数据原四格都是1000+4000，旧预算比较成立；不能用bn9000对仍4000的C/S证明9000预算下组合因果优势。checkQ能够辨别不证明已唯一定位action读取接口。该修正不要求补训C/S。

## added8为什么可用

added8任务与small8训练包交集为空；P9000、bn9000、IOQ都没有这八任务的CF正例，但B0基础训练见过正常示范，准确名称为“无CF暴露任务”。扩大模型已经见过added8 CF，不能当本格相同曝光对照。

已有冻结面板每轮：arm75条/60独立场景，object89条/67场，push280条/160场，其余动作125条/100场，原步骤910条/160场。两噪声重复不加倍独立场景数。足以做此单格探索，不追加先导诊断。

原4000步P/bn的added8换手为36/36对38/38，push95/81对89/84；这里没有稳定旧瓶颈push优势，不能把held8的优势直接当作added8基准。补齐P9000/bn9000再解读IOQ。

用added8做本轮选型、held8最后一轮报告，可以避免继续用held8调配置；held8的旧模型结果已经看过，不能把它说成全新盲测。先固定单个s42，结果出来后再决定下一阶段，不扩大实验矩阵。

## 当前已有验收

CPU_CHECK.json三项真实tiny Gemma前向PASS：换图和数值state→命令KV差0；换指令→stateKV差0；原stateKV/action位置差0；动作响应两路、无原观测绕过；空指令有限。真实tokenizer对不同state选择同样命令IDs，训练和服务同构。名称对齐只需检查配置路径，不重做不变的模型测试。

当前实施由训练与评测独立接续，具体RUNNING/WAIT以新部署回执为准，注册不等于开训。暂停C/D、已跑结果及技术失败原件都保留。

来源：G4_PROGRESS.md marker claude-ioq-arm-20261109；training/textquery_20261109/{textquery_model.py,CPU_CHECK.json,README.md}；validation/added8_e0_20261106/reports/r{0,1}_4261505e3f61/SIX_PANEL.json；training/coverage_20261109/data_manifests/small8.json。


落地状态（06:12Z）：名字ioq已统一，四台H20持久候卡，尚无训练；P9000 added8首项已在A100-2 GPU6开始。IOQ added8/dev/core及P9000/bn9000参照共51项，held8最终8个描述锁定；C/D保持暂停。真实证据见上述G4最新marker gpt-ioq-deployed-20261109及两份发布清单。
