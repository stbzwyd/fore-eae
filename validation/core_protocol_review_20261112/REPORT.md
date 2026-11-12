# Core 与旧 50 任务场景的协议核对（2026-11-12）

结论：原 core 的正结果真实存在；换到旧场景后，执行 25 步仍没有复现整体优势。已排除“原 core 全部只允许 400 步”这一猜测。场景切换还同时改变了命令中的手、物体描述、措辞和噪声实例，不能只归因于物理初始位置。

| 面板 | B0 | 扩大 plain | 扩大瓶颈 | 瓶颈−plain |
|---|---:|---:|---:|---:|
| 原 core160，execute25 | 107/160 | 106/160 | 122/160 | +10.000pp |
| 旧场景160，execute25 | 100/160 | 113/160 | 110/160 | -1.875pp |
| 旧场景160，execute50 | 89/160 | 93/160 | 92/160 | -0.625pp |

原 core 同场景 27 赢 11 输；旧场景 execute25 为 21 赢 24 输，95% CI [−10.0,+6.25]pp。旧场景 execute50 为24赢25输，CI[−8.75,+7.5]pp。不能把“没复现”写成“确定没有任何效应”。

| 任务 | 原core B0/plain/bn | 旧景25 B0/plain/bn | 旧景50 B0/plain/bn | 原core bn−plain → 旧景25 | 原/新原生步数限制 |
|---|---:|---:|---:|---:|---:|
| beat_block_hammer | 19/18/19 | 18/20/19 | 16/18/20 | +1 → -1 | 400 / 400 |
| blocks_ranking_size | 12/8/6 | 9/6/6 | 9/7/7 | -2 → +0 | 1200 / 1200 |
| click_alarmclock | 11/17/20 | 7/14/18 | 12/13/14 | +3 → +4 | 400 / 400 |
| click_bell | 12/6/15 | 13/12/15 | 13/10/13 | +9 → +3 | 400 / 400 |
| handover_block | 16/14/15 | 11/15/14 | 8/13/13 | +1 → -1 | 800 / 800 |
| move_can_pot | 13/14/17 | 15/16/15 | 13/16/10 | +3 → -1 | 400 / 400 |
| move_pillbottle_pad | 18/20/20 | 18/19/15 | 11/12/11 | +0 → -4 | 400 / 400 |
| move_stapler_pad | 6/9/10 | 9/11/8 | 7/4/4 | +1 → -3 | 400 / 400 |

每个格子的分母均为20。原来的16场净增益中，铃贡献9场。换面板后铃的优势少6场；罐、药瓶、订书机各少4场。变化并不均匀。

## 实际一致的部分

- 同一B0 /30000、扩大 plain /9000、扩大瓶颈 /9000 权重路径；三个模型各自的 norm_stats 当前 SHA 与新评测记录一致。未重读12GB权重重算历史不存在的digest。
- demo_clean；相同官方原生环境加载器、14维绝对关节控制、三相机和本体状态输入、官方归一化/反归一化；horizon50、denoise10。
- 每个任务的原生时长完全一致：积木排序1200、交接800，其余400。原core不是统一400。
- 噪声算法相同：SeedSequence([42, scene_seed, episode, call])，replicate0不追加seed项。
- core用EaeAdapter直接调用sample_actions，旧景用官方policy.infer；后者会拆分JAX key，但两个采样器在显式noise时均不使用该key生成噪声，且推理不做随机增强。这是源代码等价判断，未新增GPU数值测试。
- plain原core有被动输入/排序诊断wrapper；读取已有观测，不改变动作、步数或成功字段。

## 实际改变的部分

| 项 | 原core | 旧场景25/50 |
|---|---|---|
| 场景面板 | 20261029_100pt，ep20–39 | 历史50任务面板，ep0–19 |
| 命令 | 与各自场景绑定的命令 | 换场景时也换命令，既有措辞变化也有手/物体参数变化 |
| 噪声 | 同一算法，但输入新场景seed和ep20–39 | 另一批seed和ep0–19，因此噪声样本也不同 |
| 执行长度 |25|分别25或50；25与50只在同一旧景面板内作直接比较|
| 日志/服务 | EAE服务、可选录像 | 官方Adapter包装、全量录像/输入hash |

命令例子来自各面板第一场，是分布差异的证据，不是同一状态下的因果配对：

- click_alarmclock：原core `Use the right arm to press the alarm-clock with digital display button`；旧景 `Tap the digital screen alarm-clock's top button with the left arm`。
- move_stapler_pad：原core `Set the blue stapler with shiny silver parts onto the Red colored mat.`；旧景 `Slide the handy blue stapler with metal parts to the Cyan colored mat.`。
- handover_block：原core `Hold the red block with the left arm, pass it to the right arm, and place it on the blue pad.`；旧景 `Grasp the block in your left arm, pass it into the right, and place it onto the blue pad.`。

| 任务 | 原core 左/右/同时/未提及 | 旧景 左/右/同时/未提及 | 共享完全相同的caption种类数 |
|---|---:|---:|---:|
| beat_block_hammer | 2/4/0/14 | 6/4/0/10 | 0 |
| blocks_ranking_size | 2/0/10/8 | 0/1/7/12 | 3 |
| click_alarmclock | 5/8/0/7 | 7/2/0/11 | 1 |
| click_bell | 6/5/0/9 | 4/9/0/7 | 0 |
| handover_block | 0/0/20/0 | 0/0/20/0 | 6 |
| move_can_pot | 5/5/0/10 | 10/4/0/6 | 0 |
| move_pillbottle_pad | 3/8/0/9 | 4/6/0/10 | 0 |
| move_stapler_pad | 6/5/0/9 | 3/3/0/14 | 0 |

这些只是文字中 left/right 的出现计数；空间位置描述也可能出现这些词，因此不把计数当作专家指定手标签。完整160条语言/seed证据在REPORT.json。

## 可作出的解释

原core数据支持这批任务/场景上的执行增益；旧场景反映该增益尚不稳定。execute25提高了三个模型的总成功数，但这一个改动没有把瓶颈相对plain的优势找回来。按任务拆开后，铃/闹钟仍是正方向，搬运任务出现损失。究竟是场景、资产、文字参数还是随机采样导致，现有对比不能单独识别；复用原协议的新场景可以检验该优势能否继续出现，不能保证结果方向。

## 来源

原始结果目录：
- 原core B0: `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/closed_loop_20261110/results/B0/closed1110_B0__core160_r0`
- 原core expanded_plain: `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/p_continue_20261107/results/expanded_plain_core/expandedplain_20261109_core_e1_r0`
- 原core expanded_bn: `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/p_continue_20261107/results/expanded_core/expandedbn_20261108_core_e1_r0`
- 新旧场景25及50配对: `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/exec25_oldscene_20261111/REPORT.json`
- 旧50vs新25首场输入恒等核对: `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/exec25_oldscene_20261111/SMOKE_INITIAL_INPUT_PARITY.json`
- 本报告仅新增分析文件，没有修改任何历史结果或队列。
- REPORT.json保存当前源码、场景面板、结果摘要的SHA256。历史core未保存完整代码/权重hash，因此不声称跨日期逐位身份得到历史证明。
