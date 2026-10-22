# E5 跑完后的复核清单

2026-10-22，按用户要求：**等当前评测跑完，再进行下述 GPU 重打分和评分路径修正。** 本清单不代表这些后处理已经完成。当前运行的 spec、worker、选择规则、已有结果均保持原样。

## P0：两条评分路径，margin 暂不能用于结论

用户提供的 1400 个 step 条件候选观测：`check - check_true` 均值 -1.19、标准差 0.87；同调用内候选分数标准差 1.11；两种打分 top-1 一致率 67%。这些数字作为用户观测记录，本次没有重新运行 GPU 复核。

源码确认两条路径的输入表示不同：

- `Pi0.sample_and_check()` 对去噪后完整的 `(50,32)` 模型动作直接调用 `_ck_predict()`。
- `AlohaOutputs` 只返回前 14 维；`op=score` 将这些绝对关节动作经过训练输入变换，再由 `PadStatesAndActions` 补零到 32 维。
- 因此 score 路径后 18 维与训练输入一致地为零，而生成路径的这些维度可能非零。候选自身不执行的维度仍能影响检查 token。
- 前次 held-out 验收验证了 `op=score` 在相同 batch 布局下复现历史分数，没有检验生成候选的两条路径是否可比。此前发现的 BF16 batch 布局误差与这次的表示路径差异是两个独立问题。

当前原始 margin 混用了生成路径的指令分数和 canonical 路径的真实 caption 分数，标记为 **待复核，不用于有效性结论**。误差可能影响 AUROC，但偏差方向不应在未重算前固定断言。单路径的 raw score AUROC、raw ranking AUROC 可继续作为原始路径的实测结果；这不保证 raw 路径具有训练一致性或与 canonical 选择等效。

跑完后的执行顺序：

1. 用空闲 GPU，在同一 observation、同一 caption、同一批候选及相同 batch 布局下比较 raw 32 维、仅补齐维度归零、完整输出—输入往返后的评分，分别量化真实 14 维往返误差、后 18 维影响、prefix/数值路径影响。
2. 所有 margin 的两侧统一走 `op=score` canonical 路径；同 caption 时两侧应一致，候选 top-1 应一致。验收必须显式包含这个恒等条件。
3. 对反事实条件和真实 caption 都在**同一份重建 observation**下评分，另存 `score_inst_canonical`、`score_true_canonical`、`margin_same_path`。保留所有原始分数。
4. 对 oracle 已逐个执行的候选，可以重新计算 canonical 排序和 canonical top-1 的已有 follow 标签。
5. 对 closed-loop，事后重打分不能改变当时已选动作后的状态和结果。若要评测用 canonical score 进行在线选择的策略，需要新实验名和新的 rollout，不能把旧 score arm 的成功率重新归属于新选择器。

### 存档不足会影响后处理时间

本次已只读核查真实 NPZ：保存了 cands、check、check_true、chosen、call_start、call_executed 及 EE/物体/夹爪轨迹，**没有保存各调用的输入图像或 14 维 joint state**。因此无法仅把动作文件重新发给 server 就完成全部条件的正确重打分。

可利用 expert.pkl、chosen、cands 和 call_executed 从步骤起点重放真实执行前缀，再重新取得每次调用的 observation；需要检查重放 EE/物体轨迹与原始轨迹的漂移。超出容差时不能把重建结果标成原始 observation 的精确复现。oracle 的候选生成存档保存了起始 state，可用于额外核对，但图像仍需重建。

重建和渲染本身需要仿真时间。应先小样本测量重建与打分成本，再给全量预算；当前不能承诺“几分钟”。后续新 arm 应保存每次调用的图像/state 及 observation 哈希，便于离线复核。

## P1：场景配对与有效分母

- E0 的 beat_block_hammer 20 个专家缓存缺失；blocks_ranking_size 另缺 11 个。原 E0 源缓存配对覆盖为 129/160。
- 用户指出 bbh episode 5：first 专家规划失败而 score 成功；episode 15：两组均失败。本次查看已有结果也确认了这些规划失败记录。
- 当前报告用专家计划哈希和相同指令检查配对，继续保留此要求。重新规划的相同 seed 不自动视作同一计划。
- 单独报告：完成文件数、专家规划失败/跳过数、有效 rollout 数、与 E0 同计划的场景数、first/score 可相互配对的条件数。不要把含 skipped 的“完成场景”混同有效样本。

## P2：实际耗时

用户观测为约 12.7 分钟产出 108 个 rollout，估计每组约 3–3.5 小时、后续 N=16 oracle 约 2–3 小时以上。原因包括 step 条件、N=8 采样、多一次 score 请求，以及回放/渲染和并发 server 排队。

这些是现场估计，不继续引用规范中每 arm 0.5 小时的乐观预算。后续按有效 rollout、调用数量、条件数、预热时间和实测并发吞吐更新预测；不先给固定完工时刻。

## P3：oracle 和 caption 的解释范围

- oracle 执行首个 chunk 的固定 50 个动作，不代表完整抓取/放置成功率或多次闭环采样的理论上限。
- 当前 follow 是指定手末端移动或接近指定物体的代理标签，不能直接替代指定手实际持物和完整指令达成。
- caption 使用未合并的 move 步骤，与 E0 一致；不能拿训练中的 merged caption 直接替换后仍声称是相同评测。
- 结合 [RoboTwin/阶段计划审计](E5_RoboTwin_audit_and_stage_plan_20261022.md) 的持物前提和可达性未知标记解释低 oracle，不把未知可行性直接归结为策略能力不足。

## 状态与交付

以上事项均为 pending。自动管线生成的原始 `report.json` 即使写为实验 complete，其中混合路径 margin 仍需完成本清单 P0 才能作为正式结果引用。后处理采用独立目录与 sidecar，不覆盖既有 eval/results 原始记录。任何 Stage 3 训练仍在讨论阶段。
