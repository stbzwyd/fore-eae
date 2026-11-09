# 研究证据与决策日志（2026-10-26）

本文件保留证据、可支持的判断、竞争解释、被修正的说法及下一项可证伪检验。后续只追加日期化记录；不把旧推测悄悄改成“从一开始就知道”，不只保存最后的成功结果。逐次原始运行状态保留于 G4_PROGRESS 和 validation/recovery_live_20261026/fragments/。

## 17:40 北京时间：排期纠正

用户明确：尽量快完成关键科学检验；一月底只是截稿信息，不作为缓慢排期的依据。此前“按一月底安排”的表述不准确。现有队列本来没有等待一月底的日历条件；满足数据/资源/冒烟条件即接续。现在优先消除实际关键路径（权重传输、基础数据串行图片写入），不靠缩小评测面板或降低验收标准提速。A100不开新训练、H20-1/2不用的既有约束仍保留。

## 目前完整的行为证据

以下都是已完成的同口径 E0 v1.1 面板，不混入正在跑的PCC主臂片段。arm为专家可行102行；object为专家可行、可计算结束状态 nearer 的90行；motion为非trivial且检查器可判的290行。这些是行为代理指标，不等同于每类指令的完整操作成功率。

| 模型 | arm | object endpoint nearer | motion judged follow |
|---|---:|---:|---:|
| ctrl s42（无CF） | 4/102（3.9%） | 11/90（12.2%） | 37/290（12.8%） |
| ctrl+PCC s42 | 6/102（5.9%） | 16/90（17.8%） | 45/290（15.5%） |
| v2 s42（CF） | 91/102（89.2%） | 83/90（92.2%） | 45/290（15.5%） |
| v2 s43（CF） | 87/102（85.3%） | 87/90（96.7%） | 37/290（12.8%） |
| v2+ckNCE s42 | 97/102（95.1%） | 87/90（96.7%） | 50/290（17.2%） |

CF的s42相对ctrl42：arm +85.29pp，配对任务/场景bootstrap CI [80.95,90.00]pp；object +80.00pp，CI [71.74,87.64]pp。两个v2 seed都有很大的arm/object水平，但ctrl43尚未齐，不能提前写成“两个seed的完整同seed A/B比较已完成”。motion没有同样清楚的提升。数据里没有正确motion CF正示范是事实，但“因此数据缺失是唯一原因”仍是待检验解释。

## 机制：少做原动作不等于会做正确替代动作

ctrl42→ctrlPCC42，在同一290行中：

| 联合类别 | ctrl | ctrl+PCC |
|---|---:|---:|
| 正确跟随、未完成原动作 | 37 | 45 |
| 原动作、未正确跟随 | 221 | 148 |
| 两者都不是 | 32 | 97 |
| 两者都是 | 0 | 0 |

这不是只比较两个边缘成功率：原来221条original-only中，22变成正确跟随，60变成neither，139仍做原动作；原来37条follow中，23保留、7退回原动作、7变成neither。因此正确跟随净增只有8条（+2.76pp，95%CI [−1.03,+6.55]pp），而neither净增65条（+22.41pp，CI [19.31,25.52]pp）。另308条unknown motion独立保留，不能算成neither。object代理可以同时满足两个条件，不能强制塞成互斥三类。

支持的判断：在这批固定数据和该训练设置下，抑制照旧行为与定向生成正确替代动作可以脱节。不能把neither直接命名为停滞、乱动或物理失败，需要轨迹证据；不能把一seed现象推广成所有负样本方法的定理。

竞争解释不能丢：ns03并非只改变错误字幕分支——true侧没有stop-gradient，因此活动hinge也加了普通正例FM梯度；有效PCC覆盖率、负例质量、梯度方向和曝光也可能影响结果。“没有替代动作正例”是很有动机的解释，但尚未被单独识别。s43联合转移复现、四模型交互项和补正确push示范是下一批判别证据。

## 检查头（H_C）：修正“已证明没有用”

v2→ckNCE42：arm 91→97/102（+5.88pp，discordant wins/losses=7/1，登记sign-test p=.0703）；object 83→87/90（+4.44pp，p=.289）；motion 45→50/290（+1.72pp，p=.568）。描述性任务/场景bootstrap的arm区间[+0.98,+10.68]pp，与小离散样本的精确sign-test结论敏感性不同，两种结果都保留。

可说原登记“三项sign_p均未低于.05”的规则满足，不能据此证明效果等于零。arm方向值得保留，但只有一个seed；motion改善不可靠，且可判motion中的neither 71→117。后续应直接计算PCC−ckNCE的配对差值，而不是比较一个显著、另一个不显著。checkQ能判别但策略不变本身也不能单独证明损失位置的因果机制：冻结/训练范围等条件需要匹配。

## E1：哪些非劣结论现在可以写

H20固定ctrl42与v2_42、160场景×两noise replicate：198/320 vs206/320，v2−ctrl=+2.50pp；任务分层、场景成簇并保留两rep的配对10000次bootstrap 95%CI [−3.125,+7.8125]pp，单侧95%下界−2.1875pp >−5pp。

因此支持这一固定模型对、固定dev8设置下的5pp非劣；双侧CI含0，不能说成功率提高。这是两个噪声复测，不是两个训练seed，不能借给PCC或新motion训练作约束通过证据。旧195/320计数门槛不等于统计非劣。

## PCC：主结论仍缺完整行为结果

17:39北京时间现有监控：两个v2基线均160/160；v2PCC42为100/160、v2PCC43为34/160，均未完成，自动主状态WAITING_DATA。ctrlPCC43与ctrl43仍待权重/E0。禁止用任务组成未齐的前半段成功率替代完整指标。

10月25日05:00已登记的PCC v2主判据不改：290行、两seed共场景抽样、10000次任务分层bootstrap；正＝合并CI下界>0且两个seed各提升至少5pp；负＝合并CI上界<5pp；其余完整结果才叫统计不确定，并按登记补官方ep20–39。缺数据叫WAITING_DATA。原object门槛要8/90但最大headroom只有7/90的不可达问题保留，不能悄悄改成可达指标。

训练FM健康、logratio高、held-out误差排序好都不是rollout跟随提升的证明；FM误差也不是经归一化的动作生成概率。目前站住的是数据效果和描述性行为分析，action-head训练目标的论文主贡献尚未站住。

## 动作正例：为什么做，以及结果如何解释

新增grasp→push私有seed≥200000：229次尝试，82对严格物理正例；55对训练、11对validation、16对test。55对是110段/8845帧，其中push4796帧。训练正例覆盖5类任务，药瓶为0；147个recipe失败不当作物理不可行负标签。validation/test只留出新增motion示范，原v2数据已见私人ep0–29，不能叫模型层面完全未见场景。

判别实验为同H20、同B0/30000初始化、同5000更新预算的v2与v2+push，seed42/43；不是给已训v2额外5000步再与旧v2比。沿用原sampler与总CF比例.25，但旧CF各类曝光约下降9–11%，所以估计的是整个固定数据增强方案的效果，不能归因为某种新loss。push仅约1.31%的全部训练抽样，5000步期望约4187次push帧抽样，不是4187条独立示范。

主要面板已在训练前冻结为完整174条grasp→push（包括复合指令和示范未覆盖任务）；完整290条motion作次要结果，不择优改分母。正式开训仍未发生，先等数据和50步真数据冒烟。若提升，支持正确替代动作监督能改善这一设置；若不升，按预登记报告，同时检查有限样本、曝光、可行性与训练内是否学会，不能直接推出“数据无用”或“所有motion都不可学”。

## 值得保留的早期修正

1. 最初似然探针v2 arm约.55未过原.85门槛；动作块约78%跨入下一步，完全在本步内时约.83（B0约.63）。跨步解释是看到数据后得到的，原FAIL保留、override另记，不能写成预先假设。
2. PCC若平均32维，可只破坏18个执行不用的padding维；因此训练前改成只算真实14维。这是防目标被绕过，不是PCC有效性的证据。
3. 只对本步内动作块做PCC减少跨步骤错误约束，但也改变有效曝光。allfr等消融不能忽略覆盖率变化直接归因于语义规则。
4. P5的20步logratio约−2e-6不构成正负证据；总目标同时改变true/CF误差，比值无单调保证。保留为诊断，不能把它改写成“方向测试证明PCC”。
5. 旁路check分数与策略行为分开看；正确替代动作的监督与新loss形式也要分开看。若以后做响应项，必须用同初始化/预算的“配对FM”对“配对FM+响应项”最小对照，架构编辑头继续搁置。

## 尽快推进的实际关键路径

PCC两主臂E0已经与后两个checkpoint传输并行。17:39时权重已校验30.001/49.761GB、无拒绝/失败/重启；剩19.759GB，交付均速约1.91MB/s，对应约2.5–3小时量级（条件估计，含在途块误差，不保证）。原CF51.1GB已压至13.16GB、motion压至1.51GB，待四权重完成自动接续，不重复低效原始文件传输。

H203基础数据重建17:38为186/2500、44752帧，175核host负载约16，自有转换进程合计约1核。证据指向单图片writer瓶颈；正在验证扩CPU亲和性及新writer并行variant。只允许保持数据/顺序/语义验收不变的提速，不杀未知进程、不让两writer写同一dataset。

以后每次关键节点追加：时间、输入/源码/结果证据、观察到什么、现在能/不能支持什么、哪些旧判断需修正、下一项何种结果会改变判断。工程进度另记G4；研究判断不被工程日志淹没。

本次证据快照：`validation/research_decisions_20261026/20261026T094641Z/manifest.json`（逐文件SHA，避免持续更新的状态文件覆盖观察时刻）。


## 17:45–17:50 北京时间：提速已实施项与研究表述精度

09:44:57Z已按精确PID出生时间/UID，把自有converter3868780、writer3868821等9个线程的CPU affinity从2核扩至8个当时空闲核[0,4,8,10,11,12,16,22]，避开当时E1实际运行CPU，nice15不变，源码SHA不变。尚未证明端到端提速，不能把资源扩大当效果证据。单图片writer仍是主要嫌疑。

已确认安全episode边界hook：STATE/STOP_AFTER_EPISODE在该episode完整SHA/语义验证和fsync journal commit后退出，keeper跟随STOPPED退出。正在做独立same-episode writer1与writer8真实benchmark，只有数据/顺序/编码内容/metadata验收通过，才允许新variant在旧writer完全退出、同worker.lock单writer条件下恢复已commit prefix；旧source/stop/transition保留，不改验收门槛。未把benchmark或正式训练写成已完成。

精度补充：ns03的额外true误差梯度作用在PCC有效样本及真实14维上，不能简单说成对全主FM无差别乘常数；它仍然是归因时必须考虑的竞争解释。当前严格主结果仍依赖完整rollout而非训练误差比值。

可证伪性补充：缺少motion正例并不豁免已经登记的PCC假设。若完整rollout不满足预登记增益，应如实判该设置下PCC主结果未通过；不能看到负结果后改称“不算失败”。它同时也不否定arm/object CF数据已支持的结论。新增motion正例实验用于辨别原因和能力范围，不能回写旧PCC的成功标准。


### H203 数据转换加速：真实同 episode 验证 — 2026-10-26 10:00 UTC（北京18:00）

- 已执行资源调整：09:44:57Z 对原 converter 3868780 和 writer 3868821 等9个自有线程，将实际 CPU affinity 从2核扩至8核 `[0,4,8,10,11,12,16,22]`；保留 nice15。E1允许使用全部175核，因此按当时实际PSR避开忙核；未改E1进程。旧 heartbeat 的 cpu_affinity 是启动快照，actual sched_getaffinity 已独立验证为8核。
- 真实同源96帧 episode（turn_switch 原episode9、冻结全局episode0）对照已通过：1个 writer 为8.525185秒，8个 writer 为3.197290秒，冷启动转换实测2.666378倍。两组全部训练列（包括 encoded image bytes）、features/episode/stat/task metadata完全相同，Parquet文件SHA也与原A100参考完全相同 `4a0f9db98486fed830ebcb99a3a21b16c5c1d90d9c3c3e5c69df020973484ab9`。该倍数限本次单episode实测，完整队列吞吐继续观测。
- 证明：`validation/motion_push_20261026/writer_benchmark_read_fb4650f888794437bda3f502605b21b4.json`；真实两输出和日志位于H203 `training/h20_public_base_20261026/writer_benchmark_dd0e7f6d38a84979bf69a211162f8363/`。
- NEW writer8 worker/keeper保持旧数据、source order、RNG重放、逐episode full SHA/semantic/metadata验收和同一个worker.lock。恢复/编码辅助函数AST与旧版完全一致。旧运行源码未编辑。
- 10:00:22Z 条件交接coordinator实际启动 PID4122143/start_ticks769513693，按已存在 STOP_AFTER_EPISODE hook 等待已commit边界，确认旧worker/keeper/writer全部退出后才复用已验证prefix并启动NEW keeper。当前本节仅记录coordinator已启动，不提前声称交接完成。持久日志/状态：H203 `transfers/h20_training_public_20261026/writer_upgrade_e51a625f357940229d11ad2b419db96d.log`、`conversion_state/writer_upgrade_heartbeat.json`。


### H203 writer8 实际交接完成及在线吞吐 — 2026-10-26 10:07 UTC（北京18:07）

- 10:01:22Z 条件交接完成：旧worker3868780、旧keeper3868779及旧writer组已全部退出。保留并复核原220个已commit episode、57,608帧；原Parquet未修改，journal SHA256 `58818c12aa6b48fd28bea8bc51ba22f2f45e36cbf2a06366359008ddc93eb7ff`，原STOP请求和旧源码均已归档。
- NEW keeper4122683/start_ticks769515710、worker4122687/start_ticks769515713实际运行，8writer×1thread、8CPU、0重试，继续同一worker.lock和原2500episode reference的逐行完整校验。10:06:57Z已255/2500、69,323帧。交接结果SHA256 `2c63aa00b47ea485c0a0bb9626eb2f297dbb357e12f2d43c138c192d257de023`。
- 完整队列同任务在线窗口（stack_blocks_two、均8CPU，排除handoff初始化）：旧writer1 ep200→219，5989帧/570.132秒=10.505帧/秒；新writer8 ep222→249，8439帧/170.552秒=49.480帧/秒，观测吞吐比4.710。两个窗口使用相邻不同episode，因此严格同输入测量仍为上一节96帧benchmark的2.666倍；完整剩余队列耗时不按单段线性保证。
- 同时H203a原PCC42 E1仍在运行，完整场景111/160；未改其CPU/GPU配置。
- 可回读证据：`validation/motion_push_20261026/writer_upgrade_read_cddd0c680147414daf897cb5eb5e7b8c.json`、`writer8_throughput_99eaf8e50f6f4bb4ad79e775a798f564.json`。H203守护日志：`transfers/h20_training_public_20261026/full_conversion_20261026T100042_306673Z.log`；canonical心跳路径保持不变，后续BASE_READY/finalizer/训练release门槛继续生效。


## 20:30 北京时间附近：PCC正式负结果与新方向审阅

PCC主比较完整NEGATIVE：两seed motion45→32/290、37→45/290，合并−0.86pp，95%CI[−3.45,+1.55]pp；不重定义成功。旧损失停止作为待救主方法。用户要求继续损失探索并审阅Opus新A(KI)/B(子任务/条件桥)/C(参考偏好)路线。附件原文和SHA已存validation/opus_review_20261026/。逐项核实与源码/论文依据写入docs/OPUS_IDEA_REVIEW_20261026.md。

重要更正：FM可更新VLM不是“本项目VLM已坏”的证据；原PCC有普通FM锚；FineART100/32两臂KI都关；最相关RoboTwin论文的KI组合40.7%低于Flow89.6%。不先训练ABC大组合再倒推机制，先做可独立验证的动作条件映射/正向目标模块，保留所有负结果与未证假设。


## 20:45 北京时间附近：新原型的实际进展

同输入正确endpoint损失已成独立variant（不改旧Pi0/loader/队列），kernel14、接口4、dataset8、启动3项CPU测试通过。466真实训练pair/153MB已完整sourceSHA和原规范化验收。真实v2换手pair的一次只读GPU梯度验收PASS：输出头/actionexpert有finite梯度，checkhead与18pad输出梯度0；params与checkpoint未变，optimizer steps0，GPU7已释放。这证明接线可用，不是行为增益。实现与数学限制见docs/SPEC_SAME_INPUT_LOSS_20261026.md。

Opus新B方向的language→adaRMS零初始化bridge及真实instruction span tokenizer已成NEW primitive，15项CPU测试通过；目前尚未接完整Pi0模型、checkpoint loader、server或训练，不能写成新head已验证。A(KI)/C(reference preference)仍作为受控候选，不把三件已知组件直接捆成“机制已证明”。


## 21:00 北京时间附近：新目标与结构的对照界限

新增NNX/Optax/EMA的一步toy合同测试已通过（paired/common两模式），补充此前14kernel/4接口/8数据/3门槛CPU测试；真实v2仍仅只读梯度，0optimizer更新。汇总凭据 validation/loss_common_input_20261026/DELIVERY_ACCEPTANCE_V1.json。

研究优先级更新：以相同正确正例/相同初始化预算的M0为共同对照，分别测新shared-input目标ML和language→adaRMS结构MB；不同时加KI/文本CE/偏好损失再倒推原因。M0不是旧全CF帧配方v2。B继续补NEW模型/cache/严格loader接口，当前仅primitive CPU已过，真实模型兼容/行为提升尚未验证。

55条motion的全轨迹正例实验继续；其中43条首50步尚未出现夹爪类型分叉，不能把起点pair辅助的窗口问题泛化成整套motion数据没有监督。完整旧PCC主结果NEGATIVE不改，新探索不豁免或覆盖旧负结果。


## 21:14 北京时间附近：B模型核心与对照审阅的新增证据

NEW language_condition_model.py已实现span必需的Pi0子类、一次prefix预填充/缓存、velocity与采样共用桥、strict base-init/trained-bridge loader和config.load，主动拒绝旧无span及未实现的check/fs/PCC/PyTorch路径。实际Gemma小配置18项CPU测试已通过：零桥joint vs新cache前向max_abs0，旧_denoise与新四步sampling max_abs0，KV保持bf16，输出dtype与旧一致；bridge kernel梯度0.145434，原prefix KV在只隔离bridge路径时仍有梯度0.00705273。真实3B/真实checkpoint parity未测试，dataset/trainer/server尚未接全；不能报告为新模型训练成功。最后新增guard合同在单列日志继续验收，先前失败和通过日志都保留。

新loss独立审阅PASS_SOURCE_REVIEW_PENDING_REAL_TRAIN_SMOKE，无剩余源码执行阻塞；已修NEW smoke/fresh trace命名。main的OS-entropy字幕随机性、fetch trace与optimizer曝光区别、overlap只在有效14D子空间三项限制已公开。正式训练前仍需H20 main+aux真实optimizer/checkpoint冒烟与冻结公平recipe。汇总凭据升级validation/loss_common_input_20261026/DELIVERY_ACCEPTANCE_V2.json，V1不覆盖。

当前旧实验管线继续，独立nonce/hostname验证13:01Z快照已存validation/status_20261026/final_20261026T130137_621174Z.json：四模型权重都校验交付，ctrl43 E0/E1运行；H203 base1270/2500、300395帧，CF courier已验证4.8318/13.1642GB。motion四臂仍WAIT_DATA_OR_RESOURCE，无新开训或冒烟完成声明。H201/2未访问，A100没有开新训练。


## 21:15 北京时间：本轮探索验收收尾

B最终稳定源码19/19 CPU测试PASS，模型core SHA b6f7ed2a267287b2fc04bf11f452565d4f76b044c541410e2e2b68f0a2fcf186；收据training/loss_variants/language_condition_model_cpu_acceptance.json。此前18项记录与所有失败日志保留。真实3B兼容、span数据/训练/服务器适配以及同字幕分布对照仍待完成，本轮没有正式新训练或rollout效果声明。新loss已通过独立源码审阅、31项分组CPU合同及真实v2只读梯度；V2收据保留main RNG等精确范围。

下一研究比较按相同正确正例、初始化和更新预算分别识别shared-input目标与语言条件桥；保持原PCC正式NEGATIVE，现有push数据四臂继续由持久队列等待数据。具体依据和限制见docs/OPUS_IDEA_REVIEW_20261026.md与docs/SPEC_SAME_INPUT_LOSS_20261026.md，不将已有组件组合预定为论文正结论。


## 22:14 北京时间：Claude五点review审阅与更正

已恢复生成式子任务文本推理为独立候选，条件桥不替代它。新规格/CPU合同正在补，不把现有Pi05无AR/text目标说成只换标签即可训练。条件差异诊断使用validation89pairs，真实14D同obs/common x，方向/绝对量/t/overlap一并报告，ratio大小不是桥有效性的充分判据。

全14D实际审计已纠正我此前过宽的窗口解释：55对在qpos row3/4已有动作差（action index2/3）；共同qpos+RGB只有obs0、1，fullphysical只证obs0。43/55晚于50步仅指夹爪；首50步全部有14D差异。不能把t_div窗口任意后缀当同state。普通push sampler覆盖所有后段，原push四臂/阈值/队列不改；新event锚点须物理共起点重执行或逐项证据。

详细核查/执行边界：docs/CLAUDE_REVIEW_RESPONSE_20261026.md；原始逐对证据validation/motion_anchor_20261026/audit_v1.json。新loss处理变量是common noisy x，非仅shared noise。s42筛选后s43独立确认，保留选择效应，不事后拼确认CI。


### 22:28 北京时间补充：数据与子任务核心已验收，真实诊断运行

validation诊断包已补真实11对motion，合计100pair/56group，diagnostic_only且for_training=false，与aux train actual scene交集0，200分支原归一化逐值一致。旧89包保留。完整14D锚点及ordinary sampler审计已PASS；按原5000×64预算，约2312次push抽样窗口含夹爪事件，不据此修改原push四臂。

子任务文本候选已恢复并实际新增JAX CE核心：15数据/causal/label合同测试+10真实tinyGemma测试通过，复用原embedding词表不新增参数；严格shift/EOS、compact target logits，未来答案不影响先前logits，text梯度达VLM不达actionexpert/check。实际数据pack/联合trainer/AR controller未接，不能叫子任务训练已完成。

北京时间22:25 root已启动A100 GPU7只读conditional sensitivity，冻结6pairs/3times(.5,.9,.99)/4models(B0,ctrl,v2,cf10)，216行。当前仅报告执行状态，等完整后才解释；0optimizer/0checkpointwrite。selection和证据SHA在validation/motion_anchor_20261026/CLAUDE_REVIEW_ACTIONS_V1.json。


### 22:31 北京时间：条件差异真实诊断完成及解释

B0/ctrl/v2/cf10共216行完整PASS，0optimizer/0checkpoint，参数逐值和文件stat前后不变，GPU7已释放。预先固定6pair、2任务、4场景、单Gaussian，不能拿216当独立N。t=.99方向cos：B0 arm/object/motion .289/.551/−.039；ctrl .101/.264/.100；v2 .997/.984/.153；cf10 .999/.701/−.007。

v2的object相对变化R=.08286，而cf10更大R=.09851，后者方向更差(.701vs.984)。这直接说明幅度不能替代方向；不据ratio大小判桥成败。现有v2这些arm/object样例已有准确条件绑定，不能说模型全面不看语言；motion与少数据object仍值得研究，但6案例不是整批行为/概率证明。完整time/anchor/own-input面板与解释保留在 validation/loss_common_input_20261026/conditional_sensitivity_real4_v1/INTERPRETATION_ZH.md，接受记录DELIVERY_ACCEPTANCE.json。


## 优先级更新 2026-10-26T23:15:14.415071+08:00：push四臂优先

采纳用户转述Claude优先顺序：push→扩大只读诊断→先用已有oracle/CE最小对照→cf10桥→新loss。原push当前真实尚未开训：15:05:52Z base1798/2500、402986帧，CF/combined/base READY均缺，queue/各keeper健康，4卡仍E1 rep1。保持自动queue，不用缺数据/不同recipe强开。

全量方向诊断已在A100 GPU4–7独立并行（100pairs×8模型4800行），不占H20训练；同官方E0只能模型级探索相关，不能伪rowjoin或预测能力结论。既有oracle E0已离线重算，v2 task→step +.76pp CI[−1.21,+2.73]pp；不是CE无效或自主E1上限。后续新方法screen可用5pp+p<.2，但须冻结primary和scene检验，s43独立确认，不改原push两seed。

完整决策/依据/门槛边界：docs/RESEARCH_PRIORITY_UPDATE_20261026.md。


## 研究与关键链路更新 2026-10-27T00:02:04.166326+08:00

扩展诊断已完整合并：100 private validation pairs、8 checkpoints、4800唯一行，四GPU片全部只读PASS、参数与checkpoint未变，GPU4–7已释放。7模型同H20 E0 raw来源全SHA与1770行key集精确一致，保留arm102/object90/motion290；B0统一H20缺失，完整n8继续WAIT_UNIFIED_E0，不混A100。

主方向对齐→E0模型级描述相关：arm Pearson .995/Spearman .536，object .998/.704，motion −.121/−.356。CF家族内部5模型的事后敏感性：arm Spearman−.20、object .224、motion−.462，说明整体高相关可能主要是CF/ctrl分组，尚不支持筛未知新模型。命令匹配grasp→push174的次要分析仍Spearman−.561（明确为诊断协议后的次要敏感性，原290主面板不改）。

独立raw专家审计：11/11 motion的H50未覆盖grasp/push完成，grasp首次成功frame55–73、push77–88；因此局部approach方向cos低不能推断“不会push”。完整分析源在validation/loss_common_input_20261026/full_validation_association_H20n7_v1/，独立窗口审计在full_validation_merged_v1/INDEPENDENT_MOTION_HORIZON_AUDIT.json。

P1真实故障修复：旧PC CF carrier14:45第39块source截断三次，14:51进入ALERT，保留未改。source原chunk39在A100完整SHA正确。NEW ACK-v2将每块exact-N+SHA验证后回ACK，再严格匹配显式footer；937B实际proofPASS，第39块256MiB已源/目的SHA双验，23:45时累计10.737GB，最新自动telemetry 2026-10-26T16:01:08.357255+00:00 已11.274/13.164GB，健康producer继续只补缺块。controller/keeper加已知transport退避重试，INTEGRITY硬停；新增standby supervisor只在已知终态transport且无活producer时启动一次独立fallback，不动健康v2。所有v1错误和旧prefix保留。canonical pointer transfers/g4_data_ack_20261026/ACTIVE_RECOVERY.json，最新状态validation/motion_anchor_20261026/ack_pc_fallback_v3_latest.json；不要重启旧ALERT controller。

H20原push四臂仍不依赖subtask/bridge代码，原采样/174主面板/MEI5pp/双seed登记保持。基础转换最近实测1839/2500、约4.1–4.3ep/min，暂无提速实测，未因假设改live writer。旧A100新训练截止仍生效；已向用户异步询问是否解除以利用A100八张现空卡，未收到答复前不在A100新增训练。H20恢复/评测/数据准备继续。


## 本轮收尾补记 2026-10-27T00:12:16.985595+08:00

### 科学判断与执行边界

push四臂是两个配方（匹配v2控制 / 同预算加入55条motion训练pair）各seed42/43，不是同时开发四种新结构。它直接检验正确替代动作正例的增益。新loss路线继续保留，后续与同正例/初始化/预算FM比较；PCC原正式NEGATIVE不变。筛选新方法的s42规则不改变既有push双seed登记。

8模型全量100pair诊断完成；同H20 E0关联仅7模型。motion方向不预测当前E0排序，CF家族内部arm/object排序也弱，不能设为新训练硬门槛。11/11 motion短H50不含完成事件，这进一步限制“低方向=不会push”的解释。已有oracle task/step离线对照与未来CE辅助训练效应分开。研究优先级与反证均保存，不删除早期判断。

### 传输最新状态，不把alive当完成

自动遥测时间 2026-10-26T16:11:12.506103+00:00，supervisor=FALLBACK_ALREADY_RECORDED，v2=HARD_STOP_UNCLASSIFIED。v3={"status": "BACKOFF", "heartbeat_utc": "2026-10-26T16:11:10.818424+00:00", "completed": [], "active_root": "/home/yandongwang/workspace/fore/relay/g4_chunked_20261026/data_run_cf_base_ack_20261026_v3", "verified_bytes": 11274289152, "total_bytes": 13164246766, "producer_phase": "AUDIT_EXISTING"}。旧v2元数据通道unframed错误触发预置一次fallback；第42块曾source ACK验证，但尚无目的CHUNK_RECEIVED，不计新增verified。累计11,274,289,152 /13,164,246,766 B（85.64%）。严格校验/恢复机制已实际验收；网络仍在退避重试，不能宣称整条训练链路已修好。旧错误、旧根与有效prefix保留。

### A100审查稿与权限边界

validation/a100_motion_acceleration_20261026/PLAN.md与proposed_plan.json已交付。数据/norm/B0/源码差异与四臂argv已审；wrapper未实现、没有A100新训练或smoke。requires_explicit_a100_deadline_override=true。唯一待用户答复是是否解除WEEKEND_PLAN_20261024.md:24的“周一00:00Z之后不再开始新的臂”；已有异步问题保留，不重复索要认证。H20准备与评测不依赖这个答复。

### 每机每卡状态（采集时间明确）

A100-3本机在2026-10-27T00:12:16.985595+08:00实测，每行index/MiB/util：
```text
0, 0 MiB, 0 %
1, 0 MiB, 0 %
2, 0 MiB, 0 %
3, 0 MiB, 0 %
4, 0 MiB, 0 %
5, 0 MiB, 0 %
6, 0 MiB, 0 %
7, 0 MiB, 0 %
```

H20-1/2未访问，也不占用。H20-3/4本轮最后有界回读若无合法nonce+hostname结果则当前态UNKNOWN，不把缓存写成当前。最近H203完整GPU快照15:05:52Z：GPU0/1/2/3无compute、GPU4/5/6/7在ctrl_s43 E1rep1；15:15–16Z只读性能报告base1839/2500。最近已验证queue jobs={}/smoke=null，READY未齐；不能报告push已开训。H204旧完成/卡表仅保留对应原采集时间，最新状态以单独远端回执为准。


## 用户新决定已同步：探索/确认两档与A100探索批（2026-10-27T10:44:39.559524+08:00）

用户在本轮聊天明确确认：A100-3在push后继续E1–E4探索，各s42/5000更新；50步运行正常即开训，不以P5、方向对齐诊断、机制解释或显著性阻挡探索。关键面板174/290提升≥5pp即晋级；无信号最多微调一次；晋级s43仍需单独申请。E5是push checkpoint推理CFG，无新训练。该决定取代后续新探索中的额外诊断前置，旧PCC负结果和原push双seed确认登记不变。

执行版：docs/EXPLORATION_BATCH_20261027.md；机器清单：training/exploration_20261027/arms.json。主配方保留B0/30000 fresh、5000、batch64、8FSDP、push CF.25/原caption分布。E2薄入口已真正改为push+5000，CPU六合同通过；每步额外8pair曝光明确记账，不能将与plainpush的差异全部归因common形式。E3已简化为训练CE，无AR/调度前置，真实joint runtime在实现。E1保留check路径的桥、新E4冻结reference偏好分别实现，不再停在文献或机制诊断。

A100 push已启动真实50步smoke链路，keeper PID3460272，启动UTC2026-10-27T02:43:26.967796+00:00。旧v2 source SHA不全一致，按用户已写回退方案顺序fresh control42/push42/control43/push43；生产均从B0重新开始。NEW launcher/controller只复用旧稳定执行器，无旧代码改动。启动记录training/motion_a100_20261027/ROOT_START.json。尚未报告smoke通过或正式5000训练完成。


## 第一批探索已落成并纳入持久队列（2026-10-27T10:54:50.040396+08:00）
用户授权已落实：controller/keeper均启动，当前WAIT_PUSH；push当前SMOKE_RUNNING/尚无完成更新。推理CFG实现也已CPU验收，等待push checkpoint。所有CPU验收只证明接线可用，不提前报告行为增益。
探索配置SHA=2c3866a7f277b2928a833c7451ebfcb900962368bef8b0fdc65a7f8c00be06c0，共同push数据summary SHA=26501dc2f22275eeeccdb6a55d87d6bfebc41e788a71f0cac039a088733aaa91。
|臂|变化|当前状态|CPU凭据|
|---|---|---|---|
|E1 explore_e1_bridge_s42|language->adaRMS zero-init|QUEUED_AFTER_PUSH_REAL_SMOKE_PENDING|training/loss_variants/language_bridge_check_cpu_20261027_v2.json|
|E2 explore_e2_common_s42|common noisy-input positive endpoint auxiliary|QUEUED_AFTER_PUSH_REAL_SMOKE_PENDING|validation/exploration_20261027/e2_launcher_acceptance.json|
|E3 explore_e3_textce_s42|training-only subtask CE, original action inference|QUEUED_AFTER_PUSH_REAL_SMOKE_PENDING|validation/subtask_text_exploration_20261027/CPU_ACCEPTANCE.json|
|E4 explore_e4_preference_s42|bidirectional instruction-swapped preference + frozen reference + SFT anchor|QUEUED_AFTER_PUSH_REAL_SMOKE_PENDING|validation/exploration_20261027/e4_cpu_acceptance.json|
|E5 explore_e5_cfg|inference only language CFG|CPU_READY_WAIT_PUSH_CHECKPOINT|validation/exploration_20261027/e5_cfg_cpu_acceptance.json|

E1–E4各独立50步finite真实smoke，正常后同配方5000更新；无诊断/机制/pvalue前置。5000均fresh B0，不续smoke。队列只含授权四个s42，完成释放全局锁并停止派作业；确认seed/额外候选不自动开。E2/E4额外正pair曝光、E3额外CE帧/tokens在receipt记录，不把差异包装成精确等FLOPs。

实际代码：E1保留原check/字幕路径并有NEW严格恢复桥权重的serve；E2入口已改push.25+5000；E3仅训练CE无AR/调度；E4冻结reference独立buffer，保留主FM+winnerSFT，真实NNX一步检验policy动/ref不动；E5推理CFG scale1精确复用旧sampling、scale0复用null分支、scale1.5 tiny模型有实际响应。H20现有旧传输/池不自动发现这些新名字，正在新增明确handoff与评测清单，尚未声称已部署。


## 探索批实际执行与新行为结果（2026-10-27T11:47:09.037768+08:00）

### 研究决定与排程

用户要求的探索/确认两档已落实。E1–E4真实入口、最小CPU接线与持久执行队列均已完成；各s42/5000，自己的50步运行正常后开训，不加方向诊断/P5/AR/pvalue门槛。确认seed仍待用户后续决定。原PCC正式NEGATIVE和原push双seed确认协议保持。

新鲜nonce回执（11:19与11:26）证实H203原push四臂早已全部COMPLETE，最后push43于北京时间10:54完成，原producer/importer也全部COMPLETE，H204旧评测已在处理这些模型。因此取消A100重复data control42/control43/push43，仅保留一条A100push42，给后续四探索臂提供同机同代码基线。这是根据新情报省去重复工作；取消项明确cancelled/scientific_result=false，不是方法负结果。原计划/旧状态与控制42中止前日志都保留。

A100现状态：TRAINING_RUNNING，active=motiona100_20261027_v2_push_s42。正式日志已经真实出现Step0，fm_loss .0151、finite；尚未完成5000。完成后现成探索队列自动接E1→E2→E3→E4。

### push s42 已有真实行为信号

两模型160scene均完整，3208原始key/指令/frames逐一相同，分母不按候选变化。冻结grasp→push174：control18/174(10.34%) → push70/174(40.23%)，+29.89pp；motion290：44/290(15.17%) →94/290(32.41%)，+17.24pp。174中的原动作123→0，neither33→104；6个任务方向都正，但不能写成push已完全解决。E1rep0 control98/160、push102/160，只报告计数，不称已证明5pp非劣。

这是s42结果，s43的完整E0还在旧队列中，未把当前数据探索信号改写为双seed确认通过。原始320scene JSON、1358NPZ sourceSHA与逐行判定已归档validation/motion_push_behavior_20261027/（S42_RESULTS.json、S42_PER_TASK.json），无新GPU重评或p值前置。该结果说明在已有push能力的普通FM基线上试loss/head有明确提升空间。

### E5 已实际跑起来，转运与调度已验收

H203空卡直接使用本地已训push42开始普通采样/CFG1.5配对E0与E1rep0；同机器同weights/noise，普通E0完成后CFG复制它的expert cache，不占训练队列。11:44真实回读普通E0 10/160、E1 20/160，两独立worker继续，CFG项自动排队；不能提前报CFG增益。H204原数据评测继续，新探索eval队列正常WAIT_CHECKPOINT。PC显式collector与共享producer.lock已工作，等待5个新A100checkpoint，仅传params/assets（不传E4reference/optimizer）。

新nonce部署/真实心跳证据：validation/exploration_eval_20261027/controller_v2_deployment/ca68474310514dac9e049a115907ed1d.json。H203keeper/controller662599/662600，H2044139975/4139976；worker626515/626516与launcher626548/626547身份前后一致，未重启。后续查看各cohort keeper_v2/state.json，旧keeper/state.json是历史。canonical transfers/exploration_handoff_20261027/ACTIVE_HANDOFF.json。

### 实际修复与保留记录

A100smoke真实完成50步且exit0；旧stdout50行完整性门槛误报FAIL（原始stdout有NUL/缺行）。使用TensorStore仅读saved TrainState.step=50，加可见finite loss与返回batch证据验收：前50batch base2371/CF829/new push38/new grasp35。所有FAIL与raw log留档，没有重训或改模型/数据。后续探索同样以saved step50为更新数依据，stdout覆盖不再挡训练。相关proof在validation/exploration_20261027/push_smoke_scalar50_proof_v3_default_exp_compat.json；正式源RELEASE更新前副本保留。

部署首版外层ProxyCommand=false参数错误已修正；之后真实PC/H20nonce经反向回执验证成功，不把早闭stdout当远端未执行。H204缺失的纯进程helper增量创建后正常。复用的旧pool tick还有局部identity变量遮蔽错误，已用NEW support/h20_pool_v2.py与NEW controller wrapper修复，仅重启准确身份的CPUcontroller/keeper，所有忙的worker和原评测保留。错误/旧版本均留档；这些是运行问题，没有新增研究验收。


## 用户追问方法贡献：数据底座与方法增益分开（2026-10-27T13:38:31+08:00）

当前已确认的s42行为增益属于push配对示范：grasp→push174为18→70（10.34%→40.23%），motion290为44→94（15.17%→32.41%）；来源validation/motion_push_behavior_20261027/S42_RESULTS.json。E1–E4尚无行为结果，E5等待配对评测，不能把数据增益记为方法增益。

本批研究问题：固定同一份正确示范，怎样让细粒度指令变化转成正确的替代动作变化。E1检验语言直接条件化action expert；E2检验共同noisy input下分支正确endpoint；E4检验同状态指令互换时的双向偏好；E3训练CE、E5推理CFG分别作为语言监督/推理侧候选。它们是待试的机制选择，尚非已成立的新方法贡献。已授权训练顺序与50步运行门槛不变，不新增诊断阻塞。

区分数据效果push−control与方法效果method−push。若E2有信号，仅优先补现成paired模式：相同pair曝光、endpoint的t²权重、初始化及5000更新，从而隔离共同输入形式。若E4有信号，最小新增对照是preference_weight=0、winner_SFT=.1及其余完全相同；E2的endpoint锚与E4的velocity-FM锚不等价，不能混用为精确控制。这些是后续确认设计，本次没有新增训练。

E4中同一个动作在原指令下为正、换指令后为负；两条指令下偏好翻转是候选切入点。不能仅凭reference/SFT、文本CE或CFG宣称新颖。已核实相关原文：FlowPRO https://arxiv.org/abs/2606.05468 已有flow-action偏好和锚定；FineART https://arxiv.org/abs/2609.36416 已有子任务预测引导动作。此次不扩文献审计、不等新颖性证明才训练。


## push主指标两seed正式结果已回传（2026-10-27T16:00:56+08:00）

来源validation/motion_push_behavior_20261027/FORMAL_e0_source_20261027T0758Z.json；源报告05:13:20Z生成，本轮07:58:50Z经nonce完整回读。四模型均160scene、相同3208raw keys，冻结主面板174。s42抓→推18→70/174（+29.89pp）；s43 28→65/174（+21.26pp）；两seed等权效应+25.57pp，按原任务分层/scene配对bootstrap95%CI[+19.83,+31.32]，原E0判据POSITIVE。motion290分别44→94、60→101，合并+15.69pp。

补集116诊断为s42 26→24、s43 32→36，合并+0.86pp。这不是接近零的基线，也尚无明确迁移增益；不能把新增push监督的效果推广到所有动作。E0正结果与整任务非劣、arm/object保留、原指令误推检查分别报告，未用本结果替这些未完成的核验下结论。摘要TWO_SEED_READBACK_20261027T0800Z.json。


## E5首次方法侧探索信号（2026-10-27T16:03:02+08:00）

源证据validation/e5_cfg_behavior_20261027/E5_S42_RESULTS.json，SHA=61b48dc1157573a456ca681d254512a0adb33570529de2907303026401e77e42；来自08:01Z H203 raw+motion判据回传。两模型其实是同一motion_data_v2_push_s42/5000，普通采样对CFG scale1.5，无新训练/数据，额外无指令前向计算。双方160scene完整、3194raw keys及captions/frames一致；不与H204数据实验的40.23%混比。

固定抓→推174中有173条在本次两臂均可用，缺move_pillbottle_pad ep17 step0：普通66/173=38.15%，CFG77/173=44.51%，+6.36pp，paired wins25/losses14。按原174对缺1条任意赋值的差值界为[+5.75,+6.90]pp，因此抓→推达到原探索+5pp晋级信号。只为s42探索，不自动开启s43，不替代确认统计。

总motion290覆盖289：89→104/289，+5.19pp（原290缺失界[+4.83,+5.52]）。补集116完整：23→27/116，+3.45pp，暂未达到5pp筛选线；固定补集有1条在本次两臂都起始即满足，按原冻结面板保留并明确记录，未私改分母。

任务成功率普通为104/160；CFG该项0条有效结果，失败为eae_run读取metadata offsets字段KeyError，不能记为成功率0或方法负结果。仅增量新增兼容server/launcher补回原API字段、保留旧错误并恢复该项；不改采样、scale或checkpoint。修复完成证据待追加。E1条件桥约4520/5000、fm .0012且bridge非零；E2–E4顺序排队。E5的正信号属于推理引导，不能提前作为E1新结构或E2/E4新loss的成功证据。


## E5信号解释与整任务恢复核验（2026-10-27T16:26:20+08:00）

新回执validation/status_20261027/022774d349544268aa1e71f9b8d293e4.json于16:24:42确认H203 CFG E1已21/160有效回合、16成功、190policy calls、0abort，无error；worker1932739/launcher1932747持续运行。当前整任务评测的metadata故障确已修复，完整成功率等待160回合，不将早期16/21与完整普通104/160直接比较。

对E5的解释：固定同checkpoint/数据/场景/noise，仅推理使用v_cond+0.5*(v_cond−v_null)后，抓→推66→77/173，25条改善、14条退步，净增11。这是固定权重下可由采样策略改善指令跟随的探索证据；支持继续研究如何利用语言条件信号。它不证明模型从不会动作变成会动作、不证明新训练损失/结构有效，也不能定位所有错误均源于忽略语言。尚无整体任务非劣或跨seed确认；未覆盖motion的+3.45pp也未达到当前5pp筛选线。当前不增加探索前置门槛，E1–E4队列继续。

H204未来待入队的同类CFG E1仍指旧metadata接口，已交同一实现agent仅增量覆盖相同兼容修复，不新增/提前启动任务、不改排期/采样/训练代码；完成部署凭据另记。


## CFG整任务中途状态与训练组合解释（2026-10-27T17:09:16+08:00）

新nonce validation/status_20261027/18b2e791a5d54721975dcf8d3a2290be.json于17:07:41回读：CFG整任务71/160，43success，1214calls、0abort，job持续running无error。前三已完整任务beat_block_hammer/blocks_ranking_size/click_alarmclock，CFG分别15/20、8/20、11/20；同机普通为20/20、9/20、11/20，局部合计34/60对40/60。不能将未完成且任务组成不同的43/71直接同完整104/160比较；也不能因步骤跟随+6.36pp称整任务非退化已成立。原评测继续不提前停。

实现为同观测/状态/x_t/t下两条语言条件flow速度v_c和v_empty组合：v_empty+1.5*(v_c−v_empty)=v_c+0.5*(v_c−v_empty)。每步仅14维执行坐标引导，10Euler步不变；空指令保留视觉/状态，不等于完全无条件。没有为本E5新增训练；这是经典CFG形式在现成flow policy上的空指令对照推理。原始CFG论文https://arxiv.org/abs/2207.12598使用conditional/unconditional联合训练，不将本次空指令支路冒称新训练出来的严格无条件分布。

44.51%与+6.36pp只是当前checkpoint、s1.5、固定面板的实测点，不是模型族、未来训练或CFG参数搜索的上界。训练改变两路预测本身，CFG改变其采样组合，可能互补、冗余或过度引导；不能线性相加收益。后续有信号的方法只补普通FM/新方法×普通采样/CFG的同机2×2，两个训练checkpoint不等于四次新训练，本轮未新增任务/组合或确认seed。训练后的单分支性能也可能超过旧checkpoint+CFG，尚未实测。

代码注意：E2/E3/E4保持普通Pi0参数接口，可结构上接现CFG；E1当前bridge_check_model通过_bridge_prepare内部生成native语言span和language_delta，而现LanguageCFG的非1/0路径只用时间adarms条件，会漏桥，旧CFG服务也未加载bridge配置。E1+CFG必须新增保留桥的两路velocity薄适配后再测，不能直接挂现server当有效组合。仅记录，没有改活跃训练文件。A100 E1已16:16完成5000；E2 50步通过后16:43正式开训。


## 最新实验回读：CFG1.5的整任务代价（2026-10-27T18:12:53+08:00）

fresh源validation/status_20261027/27bbf1974b53449a8c470c0046e622f8.json（18:10:26）。CFG整任务156/160，85success，0abort，正常运行；与其相同已完成156场景普通采样104success，配对净差−19/156=−12.18pp（CFG独有成功10/普通独有成功29）。普通完整160的最终为104，剩4场中普通均失败；即便CFG剩4场全成功，最终最多89/160，故当前单轮点估计下降至少9.375pp。整轮仍等待结束，未把此处观察冒充双rep/双seed的正式统计判定。

E5之前的grasp→push+6.36pp成立，但当前scale1.5呈现步骤跟随/整任务成功的取舍，不能只报跟随正信号或称整体非退化。保持现有评测自然完成，不借此否定尚未测完的新训练方法。

E1条件桥已5000训练完成，17:55权重16files全SHA通过并到H204；E0尚未开始，8卡被原评测占用。PC事件pipe健康WAIT_NEXT_READY、无活跃传输，无需再传该E1。E2约2030/5000、1.9–2.0s每步；fm .0016/pair_aux .0012、finite，无OOM，预计19:45–20:00训练保存完成，后接E3→E4。这些训练指标不当作行为有效证据。

已让调度agent仅有界检查H203是否能直接访问这两个A100新checkpoint及proof，若可共享则准备同机baseline/E1的空卡评测以减少排队；若需额外大中转不另开新链，不动他人GPU6及现有worker，不新增科学臂/seed。方案核验中。


## GPT 研究讨论：从 E5 的取舍继续探索动作头（2026-10-27T18:52:08+08:00）

用户要求保持 idea 探索，不把下一步收缩为 CFG 强度消融。本节是研究候选和证据解释，不是新训练臂的启动/队列变更指令；既有 E1–E4 继续原授权。

已完成空指令审计：validation/exploration_20261027/null_prompt_audit_20261027.json（SHA d7cdbf6e9545b8228921ff52d15b43e409b8bf332e51617b491a96d09b45ec57）。本地 B0 微调 pin 与 ctrl/v2/push/E1–E4 路径未见显式 prompt dropout。base 2408 个任务词条、2500 个 episode 任务、12374 条 step 正字幕、原 CF 1517 段、push combined 1627 段、paired auxiliary 607 分支，原始/清理后空字符串均为 0。step_prompt_prob=.5 是替换为非空字幕；缺负例的 token mask 是占位，不是主 FM 的空指令训练。空串仍保留 Task/State/Action 模板和视觉/状态。官方预训练是否见过空指令未知；本次未测空分支 rollout，不能确定它就是任务退化主因。

E5 的 +6.36pp 是固定权重下局部跟随的探索信号；整任务下降使当前 scale1.5 不能作为整体改进。原来的 +25.57pp 来自 push 正示范训练，不能混算。三个 motion 汇总互相包含，不是三次独立复现；跨机器/覆盖不同的 70/174 和 66/173 也不能单独估计评测噪声。补集116两seed为26→24、32→36，平均+0.86pp，目前未见明确迁移增益，尚不证明绝不迁移。

Claude 提出的默认指令对照可作为一次低成本探索；当 c_ref=c 时相减为零，整任务退回基线是构造恒等性，不能当作“实际编辑过程中仍保住控制”的证明。默认指令必须来自部署可获得的任务上下文，不能只靠 E0 专家字幕。训练语言 dropout 是合理基线，10%是候选超参；不是唯一可行路径，也不保证不掉整任务。

下一轮更值得做的主候选：让细粒度指令预测可执行的物理效果，并直接条件化 action head。当前图像/状态+指令 → 效果 token（作用手、目标绑定、物体位移/高度、夹爪/接触状态等）→ 小的零初始化条件模块/动作修正。用同状态 CF 正分支的真实结果监督效果，用原 FM 监督正确动作；混入原任务样本保持已有控制。效果 token 在训练和推理都进入动作生成，不是另挂一个可忽略的检查头，不依赖推理时专家未来状态，也不需要对整个采样过程反传。首版可复用 E1 接口和已有轨迹；具体标注字段需按真实 trace 能力落地，不预先声称标签齐全。

效果目标应来自完整步骤的真实结果；前50帧尚未分岔时，不强迫短动作块立刻产生抓/推差异，也不把分岔后的不同观测伪装成同状态。效果正确但动作仍失败也是可能结果，所以不能用效果预测准确率替代 rollout。此方向增加的是训练结构与归纳偏置，不声称凭空增加了示范中没有的信息。

与现有臂的区别：E1直接加强语言条件路径；E3仅训练期文本CE；本候选把物理效果的预测作为推理时实际使用的动作条件。潜在目标是相同示范下更准确的指令→效果→动作绑定、低数据效率及新物体/手臂组合泛化。未新增CF的116条是一个有价值面板，但不是方法贡献的唯一入口，也不要求没有运动经验的技能凭空出现。探索仍按s42、50步正常后运行的原原则；确认统计留待有行为信号，不增加机制前置门槛。

本轮核实的原始文献：
- CFG https://arxiv.org/abs/2207.12598 ：conditional/unconditional 联合训练是原始做法。
- CAG https://arxiv.org/abs/2602.17659 ：已有训练自由和VA分支的动作引导，不能把双路相减本身当新颖性。
- Coda https://arxiv.org/abs/2609.21216 ：已有冻结policy+正确示范监督的endpoint残差，所以“加残差头”本身不新。
- LIT https://arxiv.org/abs/2609.12641 ：已有终点位姿监督的latent接口；“加目标token”本身也不新。
候选贡献必须来自可验证的反事实物理效果绑定与动作控制表现；目前只是值得实现的假设，未宣称首创或有效。本轮只做CPU审计和文献核实，没有改训练代码、队列或启动新GPU任务。


## GPT 更正：效果条件动作头与旧 FORE 的重合（2026-10-27T18:56:25+08:00）

用户指出18:52讨论的“物理效果token→action head”像旧FORE。回读最终结果与实现后，这个质疑成立。撤回把该候选直接列为“下一轮更值得优先做的新方向”的推荐，保留原讨论和本次更正；归类为 FORE 变体待议。当前 E1–E4 探索的授权、队列和代码均不变，不因此启动任何新分支或重启旧实验。

结构重合：new_change5.md 已明确旧版有 relation-first comparator、残差 cross-attention、outcome 监督、共享噪声/十步可微采样的 paired response、状态相关 gate 和正常行为 keep。v14 是过去执行→当前nominal参考→actual比较→动作注入。更直接相近的 v15 已经是当前视觉/state/语言→未来16帧表征→比较/注入动作专家，无历史动作条件。因此不能只凭“回顾改前瞻”宣称跳出旧路线。新提案的实际差异是用显式物体/夹爪/手臂效果代替视觉latent，用同状态CF正示范监督，并可能改成直接条件化；这些是可测试的表示/监督变体，目前没有证据说明足以解决旧路线的控制增量问题。

核对到的终局证据：
- 缓存修复匹配5K：B0/COPY/FULL正常58/59/59（各80），自然恢复均0/12，受控均0/8；FULL对COPY正常4赢4输，没有预测额外增量。
- StarVLA v14 RoboTwin修padding正式50任务×20：B0 492/1000，FULL431/1000，−6.1pp；任务bootstrap95%CI[−9.4,−2.9]pp，不能用旧README的早期167回合替代。该结果包含联合训练整套方法的差异，不能全归因于在线注入。
- v15前瞻：开发120回合B0C-s42=69、s43=65，FS-s42=72；相对最佳续训仅+3，未达原预算门槛+6，STOP_NO_CLEAR_GAIN。不能称彻底无信号，也不能称已证实有效。
- v15.1：固定32768放大注入，匹配AUX保留同样预测训练但关闭注入；FS72/120，AUX79/120，−5.83pp，8赢15输，STOP_NEGATIVE。早期通路可读、后期gate显著缩小是观察；不能解释为模型证明未来无用、永久死梯度或唯一退化原因。守护FS36/40、AUX33/40单列，不能抵消开发损失。
- v16候选动作选择：audit64固定fork、K4，candidate0=45，oracle=49，仅4个可救回。按预设门槛停止在评分器训练前，没有DYN对DIRECT行为结果，不能写“未来评分模型训失败”。
- 官方JAX v14移植的本地status仍为inference validation execution_failed，没有正式方法行为表；不能把前述旧StarVLA负结果说成当前官方底座已经重做并判负。

研究含义：旧路线已经多次区分过“预测得更好”“信号能改变动作”和“改善真实行为”；前两者不能代替第三者。现有CF正确替代动作是新资源，但它的有效性不自动证明再加未来预测分支有效。后续继续已有动作层探索，避免在其行为结果尚未出来时，再把相近的预测/注入方案换名字立为主线。若以后重启效果表示方向，应明确它在解决哪一个旧失败机制；这是研究判断，不新增探索训练的诊断门槛。

完整来源SHA与对照结果：validation/exploration_20261027/fore_history_overlap_20261027.json。只读历史，无GPU任务、旧产物修改或队列改动。


## 用户新授权与 Claude 聊天复核：完整变体任务、数据与模型贡献（2026-10-27T19:20:21+08:00）

用户允许空闲资源上再测官方π0.5的FORE/v15附近版本；不是重启A100-2上的旧实验。当前E1–E4优先，保持训练/评测源码与队列。新准备目录 training/fore_official_v15_20261027/；资源初读H203有7空卡（GPU6他人进程不碰），H204全卡新baseline/bridge E0，A1003全卡E2后续E3/E4。具体官方邻近实现、数据/cache与50步真实冒烟仍在准备，不把已有CPU讨论写成开训完成。

对话中的关键事实更正：+0.76pp CI[-1.21,+2.73]出自 docs/ORACLE_SUBTASK_AUDIT_20261026.md 与 validation/subtask_oracle_gap_20261026/old3_task_step_v1.json。那是E0每个condition回放到expert步骤起点的task prompt对step prompt，v2 623→628/658；不是从初始状态完整闭环oracle拆分。不能据此断言标准任务经agent拆分已经测过或不能提分。

合理的新评测问题：固定同一oracle子任务计划、状态驱动的阶段切换规则、观察权限、scene与预算，只替换执行模型，比较从初始状态开始的完整任务。variant成功=原任务目标完成 AND 指定手/物体约束在关键操作中真实满足；原任务成功但用错手必须记variant失败。阶段不能按expert时间戳推进，不执行expert动作、不在中间reset。允许不同策略因实际状态不同而在不同时间进入相同阶段。此受控oracle实验隔离执行能力，不等于已实现LLM agent规划。

先准备换手、再换物体；两个面板都保留standard与variant。不以旧E0局部完成率相乘冒充完整任务表现。可行性依据必须来自独立expert的整套variant执行或明确任务物理约束，不能把单步CF grasp规划成功等同整任务成功。当前NEW eval/variant_task_20261027/是CPU合同/候选任务草案，无完成rollout结果。

关于“没有CF不可能学会”：现有观察支持场景—指令绑定使训练目标不能唯一约束反事实行为；不支持数学上的不可能，也不是只有同state CF一种办法。预训练先验、原数据已有技能、条件路径/归纳偏置可能改变泛化。原clean50步骤标注已有press=200、raise=1475、close=150个正frame事件（这里只是标注池统计），不能把没有对应CF演示等同完全没见过该动作。CF提供最直接、目前本项目最有力的正监督；结构/损失能否在0CF提高仍是经验问题，不预先判负。

贡献比较：当前E1–E4的数据基线必须是同recipe v2+push普通FM，不可直接用缺push的v2归因结构提升。对可独立运行的结构做data×structure 2×2有意义；依赖同state正反事实动作配对的损失在0CF时可能没有合法训练项，不能为了填表把损失关掉后再声称证明“方法没有数据就无用”。先在同数据下看方法增量，不为填满表拖住探索。

低数据要按独立CF场景/示范的unique数量切分；保持比较组的训练预算和抽样规则一致。cf_fraction=.25是每batch混合比例，不等于只用了25%的CF示范。若四分之一独立CF示范达到全量基线效果，可报告示范效率；不是自动意味着训练计算少四倍。新低数据训练仍待现行方法有信号后具体决定，不由这份讨论自动扩队。

本节同步保存用户意图和事实修正；不新增机制诊断门槛，不宣称新架构或变体任务已成功。


## 官方 near-v15 空闲卡实测通过与有限后续（2026-10-27T19:37:40+08:00）

用户本轮允许在空闲机器上测试官方π0.5的旧FORE/v15邻近版本。已在H20-3的GPU0–3完成真实3B FS 50更新；19:31:19启动，19:33:39退出0，完整step50保存完成，child总墙钟140.20秒，四卡现已释放。GPU6仍为他人进程，未操作；A100-3当前E2/E3/E4与H20-4当前E0保持原计划。新鲜回执 `validation/status_20261027/f5dc5f7996434108adce5a88b6ea312b.json`，独立源码/梯度/数据CPU审查 `training/fore_official_v15_20261027/validation/cpu_acceptance.json`。

小试用64条真实原训练帧及同episode+16的冻结视觉特征标签，主FM用原生RGB/proprio和动作变换。预测只见当前观测/任务文本，未来真值仅进训练损失；预测stop-gradient后通过零初始化投影加入action-expert adaRMS。此实现是near-v15简化：meanpool视觉变化、单处adaRMS，不是旧4×4空间比较器/gate/三层注入的严格复刻。既没有把旧StarVLA负结果覆盖，也不能据此断言旧问题全由框架引起。50步验证可训练和保存，不是成功率或指令跟随正结果。

为真正检验方法而非停在接线，已登记有限 `campaign_plan.json`：全量原base549787帧，fresh B0/30000，三组FM/AUX/FS各s42×5000、batch16/FSDP4、相同原任务字幕/归一化/采样器；AUX和FS都做未来预测，只有FS把预测用于动作条件。主要行为对照FS−AUX，同时报告AUX−FM及FS−FM，使用匹配标准E1 dev8/160场景。正式入口/推理适配和约6.76GB全量feature缓存的逐块让路传输正在准备；尚未开5000步正式臂。64条小试绝不充作正式数据，正式不续小试参数。E1–E4 checkpoint中转与评测优先，不自动加s43或其它参数搜索。

这条支线检验原任务下未来条件对动作控制的增量；当前细粒度主线仍是E1–E4同v2+push普通FM的比较。完整换手变体任务草案 `eval/variant_task_20261027/README.md` 已保存，但controller/runner尚未实现，不冒称已有完整变体成功率。其核心对照是同oracle计划和实时状态阶段规则、同场景与预算，只换执行模型；成功必须同时满足原目标和指定手约束。Claude引用的+0.76pp只是专家步骤起点的局部task/step prompt干预，不能用它否定完整oracle分解评测。


## near-v15 官方复测已进入正式训练；机器状态交接（2026-10-27T20:01:07+08:00）

真实接线验收：FS/3B sparse50在19:33退出0并完成保存；50条Step均finite，forecast和projection两路梯度非零，详见 `validation/fore_official_v15_h203_fs_smoke50_20261027/smoke_metrics.json`。这不是方法有效性证据：最后fore_loss=.0981仍高于同batch COPY=.0231，不能仅凭相对初始loss下降声称预测已胜基线。保存后推理发现无bias参数的None sentinel恢复错误；NEW `restore_config_r2.py` / `server_near_v15_r2.py`修复，冻结训练model.py不改。19:44真实WebSocket重试返回50×14 finite、noise SHA相同，内部FS条件开启，测试server按PID身份已退出、GPU4释放。证据 `validation/fore_official_v15_server_r2_20261027/RESULT_h203_verified.json`，原失败证据保留。

全量FM与AUX的同seed原生批次RGB/state/token/actions逐值相等，FM不需要未使用的future标签文件。19:50部署有限full_queue_r2，RELEASE SHA f2a130437a4494661ceb3f4dc8e395a9ace74f0dbf6e8d0e3ec03839a70269fc，supervisor1990651/controller1990652。FM全量batch16/FSDP4的50步在19:53:59验证保存step50，随后fresh B0正式FM5000自动启动；19:59:30已Step300，fm_loss=.0012、finite。后续顺序等已验证完整cache→FS全量50→fresh AUX5000→fresh FS5000，全部s42，三臂训完即停；不续任何smoke权重。源8f94a160…的full_queue_r2.py未改旧队列。

feature中转使用NEW256MiB ACK/SHA/footer验证、每块释放主producer锁、现E1–E4checkpoint ready即先让；带有限keeper，健康写入中。首块98.49s/2.73MB/s，但第二块明显更慢，撤回按首块外推的45–60分钟完整传输保证。FM已先训，不等待本身不使用的标签；AUX/FS只读完整校验通过的文件。具体中转状态在 `transfers/fore_features_20261027/`。

结束前机器/每卡可核实快照（不可把未核实的卡说成空闲）：

| 机器 | 卡 | 实测/分配 | 快照时间（北京） |
|---|---|---|---|
| A100-3 | 0–7 | 现E1–E4队列持有；E2已COMPLETE，E3 textCE smoke50 RUNNING。GPU0约61GB，其余约427MiB处于初始化，全部保留给该作业 | 20:00:10 |
| A100-1 | 0–7 | 未核实，不分配 | 本轮未实测 |
| A100-2 | 0–7 | 按用户要求不操作 | 本轮未实测 |
| H20-3 | 0–3 | near-v15正式FM5000，Step300，公共锁持有 | 19:59:30 |
| H20-3 | 4、5、7 | 空闲；后续本支线E1仅在空闲且拿到公共锁时使用；现本机已ready任务优先 | 19:59:30 |
| H20-3 | 6 | 他人作业约32.3GB，绝不操作；即便锁可取也不视为空卡 | 19:59:30 |
| H20-4 | 0–3 | 现v2+push匹配基线E0，61/160场景，锁持有 | 19:53:15 |
| H20-4 | 4–7 | 现E1条件桥E0，60/160场景，锁持有 | 19:53:15 |
| H20-1、H20-2 | 0–7 | 按用户要求不使用 | 本轮未实测 |

来源：`validation/status_20261027/d3ebd18289394710836d5d5da633ddac.json`、`ca0cc6e2eb8a41b894ce923f94479dae.json`及`final_a1003_fore_20261027.json`。H204两份E0尚未完整，不把局部汇总提前宣布方法正结果。

有限自动E1接线已CPU准备：每个完整5000 checkpoint在H203 GPU4/5/7最多3卡、至少1卡，沿原固定dev8/160、execute25、rep0；训完接评测、汇总FS−AUX/FS−FM/AUX−FM后退出。部署前发现旧snapshot pool的identity局部变量bug，改为NEW `near_v15_e1_pool_r2.py`预载现有已修复h20_pool_v2，真实空ready tick通过；原r1保留。最终部署/运行回读另记，不把CPU准备写成仿真已开跑。


## 官方 near-v15 自动评测链已部署（2026-10-27T20:04:37+08:00）

20:02:50在H20-3启动NEW r2 E1 watcher：keeper1995284、controller1995285，20:02:51真实tick成功；三组均WAIT_COMPLETE_5000，running/dispatch/failed均为空，尚未开仿真且未占GPU4/5/7的锁。9文件两端SHA通过，manifest SHA40f389f2a0c893b0fea79cbdb584a0c65e4464f42d55bce034af560f74d8fbb5，正确预载h20_pool_v2；server_r2保持已真实验证的12812897…字节。此前server SHA疑问是引用了旧r1消息，并未发生远端代码变化或归档，不误记成又一次修复。

训练队列的匹配FM/AUX/FS5000完成后，将自动在本机空闲GPU4/5/7中选1–3卡，每卡2个sim，执行原固定dev8/160、execute25、rep0；只对本机有完整checkpoint且可运行的既有高优先级任务让路，H204的WAIT_CHECKPOINT不阻塞。完成三组后生成COMPARISON.json/md并退出，无自动s43/新臂/变体任务扩展。checkpoint阶段/参数完整性、环境重试和进程身份沿现有helper，三条长链（训练、feature中转、评测）均有独立持久keeper。

回执：`transfers/fore_official_v15_smoke_pack_20261027/a1e65d8f4c7a4e70ad88d52faaa92ce8_e1_watcher_r2.json`。运行状态和最终表入口：`validation/near_v15_e1_20261027_r2/`（H203 namespace）。当前正式FM已实跑，AUX/FS及行为评测尚未完成，无新的方法成功率结论；没有待用户处理的连接/权限项。


## GPT 接收 Claude 23:30 决策并执行（2026-10-27T23:33:16+08:00）

用户本轮直接转达并要求查看最新review，沿已批准决定执行。读取原始 `validation/bridge_behavior_20261027/5a177ef26dbd47f392d40378c961e100/E0_V11_REPORT_h204_verified.json`：step/all为618→608/638，-1.567pp，6赢16输，场景bootstrap95%CI[-2.990,-0.149]pp；motion290为90→77，19赢32输，CI[-8.804,+0.339]pp；arm102为82→94，12赢0输，CI[+6.248,+18.095]pp。上一轮面向用户漏报step/all，因此对保真执行代价交代不完整；今后固定报六项，不只列跟随新指令。motion区间仍含0，保留下降方向和不确定性，不把“接近显著”写成显著。

沿用户授权的条件触发：完整160标准整任务，与同机ordinary-FM baseline逐key/seed/lang/协议配对，点估计delta>=-5pp才放行s43两臂。当前baseline完整112/160；若共同160有效，对应桥至少104/160。严格使用用户的点估计触发条件，不额外加CI非劣或p值开训门槛。未完整只记WAIT。s43的两个臂都是fresh B0/30000、5000步、先50步冒烟，冻结原模型/数据/配置，仅种子和实验名更换，不续s42或smoke。

确认问题是s42看完后新登记的“换手改善能否复现并保住原执行”，不是声称原motion主指标已通过。确认判据沿Claude登记：两seed arm平均增益>=5pp且s43单独为正；step/all与标准整任务不下降超过5pp；所有motion及object照实报告。实现中的后继controller只等待E4真实完成与公共GPU锁释放；press数据READY时先press，若press未ready且桥gate已PASS则先完整s43 pair；两者都未ready时等待，绝不为了避免空闲越过授权条件。后继最多press_s42+baseline_s43+bridge_s43三臂，完成即停。旧E3/E4 queue/source不热改。

press准备审计：本次新增motion110段全部来自55对grasp→push，尚无新raise→press对或新READY；原v2中已有的60条press正段不冒充本次干预数据。此前批准后未推进数据是执行遗漏。现开始NEW私有seed>=200000生成与同起点/成功筛选，目标约55对；旧generator明确的press→raise不能直接冒充raise→press。真实sim验证与数据ready另附回执。

第二版仅CPU草案 `docs/CONDITION_BRIDGE_V2_CPU_DRAFT_20261027.md`，不注册训练/不改现有参数。明确区分flow去噪时间t和动作块位置j；候选在v1全局语言条件之外增加两个固定零均值位置基的语言残差，让各动作位置可沿不同特征方向调制。现有token位置与注意力已经允许时变动作，不能从当前结果证明全局桥必然不适合motion。固定基CPU数值核验 `validation/temporal_bridge_draft_20261027/BASIS_NUMERIC_CHECK.json`，无GPU/3B模型加载/行为证据。用户明天决定是否实现和训练。

每个臂的统一报告：同机同recipe基线配对，arm专家可行、object结束状态（保留代理指标名称）、grasp→push174、其余motion116、step/all、标准整任务160；另列完整motion290作为汇总。未完整或缺条件列出coverage，不以partial、训练loss或主机存活代替完成结果。当前准实时读取23:30：桥E1 38/160、29成功；E2 E0 25/160；gate仍WAIT_COMPLETE。新的自动回传gate/有限后继/数据生成接线实际启动回执随后追加，不把设计当运行。


### 执行回执与新增分项（2026-10-27T23:41:37+08:00）

条件后继已真实部署：`training/bridge_s43_20261027/STARTED.json`，supervisor3859161/controller3859164，当前WAIT_E4_EXIT、jobs为空，不占GPU。冻结RELEASE sha eda91aeae3f73a05a77b866518e6f7e6256c698cbe687bf3d1f3a89dc921ce52。CPU合同通过实际冻结入口argv拦截、完整/partial门槛边界、同机s43 pair顺序和独立阻塞处理；无改E1–E4原队列。press单场试验不能发READY，整批final manifest和A100实际数据就位才可触发。

六项CPU报告器新增 `eval/six_panel_report_20261027.py`，sha94b0a60465b67373089b6e971e2117f3e658ca239bf7b5b4bd9deb59bbb1e57c，复用e0_v11的固定判定与场景bootstrap，保留独立新label；E0/E1未完整则WAIT，不比较不同完成任务混合。原始bridge报告的arm/object/grasp-push/step和motion胶囊中其余116均准确复现。数值回执 `validation/six_panel_report_20261027/CPU_READBACK_CHECK_FINAL.json`，新后续checkpoint中转和H20接线正在部署。

补充已有s42结果分解（不是新rollout）：hover→grasp两臂20/20；press→raise1→0/18（0赢1输）；raise→press7→4/58（1赢4输）；release→close3→0/20（0赢3输）。其余116合计31→24，1赢8输，复用同样场景bootstrap所得delta95%CI约[-11.02,-0.91]pp。这解释“其余motion约20%”混合了一个已天花板的子集和多个很低的动词，不能当作统一能力水平；保留所有动词分项。此次分解为看完s42后的分析，不增加s43开训门槛，也不证明具体因果机制。


### 自动后继接线与press首次真实执行（2026-10-27T23:57:18+08:00）

新增三臂中转/评测CPU服务已真实启动：`transfers/followup_handoff_20261027/deployment/5921d9d0d011485e9ef280ff70e31814.json`，PC controller988901/keeper988902、单source pipe hello=true；H204初版keeper2683683/controller2683685，六job全WAIT_CHECKPOINT，未占GPU。随后root读真实launch路径发现新followup名称被旧探索入口白名单拒绝，修复在新 `eval/followup_eval_launch_r2_20261027.py`，六种真实plan均PASS、错误service六种均拒绝；原入口不改。NEW pool_r2接新入口并回收报告子进程结果，部署替换仅我们尚无GPU作业的CPU控制器，原始部署记录保留；r2正式回读另记。

六项最终CPUhelper为 `eval/six_panel_report_20261027_r2.py`，sha7fe7f6a11b7c4f3ed8897da0cf5c9cf6a2226a4ae3e4fc565342df2a0faaf5c6。用真实完整baseline胶囊的镜像fixture验证完整160零差、partial不生成比较、缺采样器metadata拒绝，`validation/six_panel_report_20261027/CPU_READBACK_CHECK_R2.json`；此fixture仅验证程序不是新实验对照。调用层固定s42方法/press→同机A100push_s42，bridge_s43→新增同机普通FM_s43；不把不同训练seed当方法对照。

press已审120个私有raise→press候选；原v2的60条press正段属于既有数据，不是本次同起点反事实正对。GPU0早先因仅E5pending被阻挡，未把资源等待计为专家失败；XML随后读到12个陈旧graphics项、无compute且公共锁可取，未杀任何进程，允许逐对短租。首次实测blocks候选：同起点reset匹配，原raise Δz=+0.0681m；替代open-hand计划下压0.0819m、planner成功，但实际下压0.0205m且没有新目标contact，pair_valid=false，不入正例、不当物理不可能。原轨迹/receipt保存。后续参考官方press操作改为空中闭爪后下压，不改成功判据、不移动锚点。

press有限keeper于23:55:35真实启动（H204 namespace PID2708804），回执 `training/press_motion_20261027/deployment/7debea6cce3f490cb02c5634b1e789b8.json`。RUN=`training/press_motion_20261027/generation_v1/collection_raise_press_20261027_v1`；最多120候选、目标约55对、12h有界、逐对释放GPU/公共锁、已完成receipt可续读；技术错误和真实不照做分开记录。此刻没有宣称已有55对或训练READY。末端仅回传新增raw NPZ/receipt，A100再重验/打包并与既有82800帧CF本地归并，不回传已有大数据；反向传输与finalizer仍在准备并将在实际运行后回读。


## GPT 执行更新：按已授权备用方向采集第二动词（2026-10-28T00:03:02+08:00）

G4_PROGRESS原“第二个动词”决策允许raise→press生成管线不通时换press→raise，并要求记录。实测v5首对虽闭爪后新目标contact成立且planner成功，world下移仅约0.02046m，仍未达到原成功判据（最低0.03m，计划位移对应要求约0.0573m）；另一候选起点已接触、前置条件不成立。两对失败只说明当前候选/recipe未得到合格正例，不证明raise→press物理不可能，不改阈值凑正例。旧批的失败、原始NPZ、未执行候选与停在pair边界的记录全部保留。

现在执行明确允许的备用方向：NEW press→raise有限批，click_bell20 + click_alarmclock20个已有私有训练候选（seed>=200000，E0零重叠），不扩额外场景；计划40候选，约55对仍是参考目标，不把不足55作为新硬门槛。实际成功对数、任务构成、失败原因与短缺如实报告，单pilot不发布READY。训练逻辑名仍为已登记的motiona100_20261027_v2_push_press_s42，实际数据manifest必须记direction=press→raise，不能仅凭名字声称加入raise→press示范。

在任何新训练前记录该备用实验的解释：主直接监督面板变成press→raise18条；raise→press58条是反向迁移指标。预期是直接监督面板改善，grasp→push/arm/object/step-all和标准整任务保持；其他动词是否迁移照实报告，不把不迁移当既定结论。其余motion116与全部motion290继续完整呈现。这个变化依据生成可用性，未观察新训练结果；不更改旧push/PCC/桥s42结果或s43判定。

当前执行事实：E3checkpoint实际saved_step=5000、trainer EXIT=0（CPU只读标量，未载模型权重），队列已转E4的50步冒烟；桥标准整任务16:01Z完成55/160，当前共同55场42→44，仅部分结果，s43门槛仍WAIT_COMPLETE。后继训练守候进程活着但没有持GPU锁。H20新增有限评测调度器r2已15:58:59Z启动（keeper2720433/controller2720436），修正新任务名与launcher白名单不匹配；六个未来作业仍WAIT_CHECKPOINT，未动旧E1–E4 worker。首份六面板报告已真实产出PARTIAL（E0完整，E1未完整），不是只写RUNNING。回执：transfers/followup_handoff_20261027/deployment/e4ddacc2c37443dc93d7e2b95cc03faa_r2.json。


## 补充结果定位与持续执行回执（2026-10-28T00:14:49+08:00）

同一冻结原始报告中，换手专家可行102条分成grasp85和hover17：普通FM grasp65/85，条件桥77/85（12赢0输，+14.12pp）；hover两边17/17。因此arm总面板+12条全部来自抓取时换手，不能泛化成所有动作类型改善。该分解为看完s42后的描述，原102条s43确认口径、motion负结果和训练门槛均不变。来源 validation/bridge_behavior_20261027/5a177ef26dbd47f392d40378c961e100/E0_V11_REPORT_h204_verified.json，cells arm/grasp/expert_followed 与 arm/hover/expert_followed。

第二动词管线实际状态：旧raise→press有限批在pair边界自然退出，8实测失败/0合格、112未执行已完整留存；没有把112未执行算作失败。NEW press→raise40候选keeper2737879、collector2740079已实际启动。16:06:38Z已2/40完成、0合格。后续回读发现前三个clock候选均被near_target前置条件拒绝而没有执行，原因是旧recipe量EE到actor根pose中心（0.331–0.385m），官方任务实际操作目标为get_contact_point(0)按钮位置；这是具体实现问题，不是专家能力或方法负结果。已授权NEW独立v6 pilot按官方contact point修参考点，保留0.30距离阈值、原世界位移和新identity contact判据，不热改活collector，是否成功另记真实回执。

反向数据转运已16:12:33Z实际运行：PC controller1007798/keeper1007799，H204 source watcher2766148，单已认证channel hello=true、WAIT_EXPORT，尚未传新数据。GENERATION_FAILED传播已加入新helper，防止源端失败后无期限等待。回执 transfers/press_return_20261027/deployment/baa8b49784694afd99a61b4af5d3ebab.json。E3旧优先中转已识别checkpoint，status=TRANSFERRING（attempt1）。

A100归并后继已运行，但最初启动的/usr/bin/python3无numpy；在WAIT_INPUT且无CPU stage时，仅按身份停止自己的两个CPU进程，以共享openpi-fore-v2 Python重启同一冻结源。16:10:59Z supervisor3877960/worker3877984，numpy1.26.4、GPU禁用、WAIT_INPUT；没有动训练。回执 training/press_finalize_20261027/ENVIRONMENT_R2_STARTED.json。该后继等完整已校验回传，再调用既有validator/packer合并A100本地82800帧，并按真实有效对数发布READY；不是数据已经ready。

机器/逐卡快照（2026-10-27T16:06:38Z，证据 validation/status_20261027/42a7184b115e4d03a21c6986bfa9a914_final_machines.json）：A100-3 GPU0–7归E4冒烟，当前初始化；H20-4 GPU0第二动词逐对采集（间隙释放），GPU1–3 E2整任务30/160（23成功，仅进度），GPU4–6 E2步骤70/160，GPU7条件桥整任务60/160（48成功，仅进度）；H20-3 GPU4/5/7官方FORE FM整任务76/160（54成功），GPU6其他用户32.3GB不动。H20-3 FM/AUX训练已完成，GPU0–3暂时无compute，但GPU0残留92MiB大于旧<=32MiB门槛，FS队列WAIT_RESOURCE；正用NEW CPU调度入口修空闲判断，不重跑FM/AUX或改变训练，实际启动另记。


## 采集推进修正：单对失败不阻止其余私有场景（2026-10-28T00:20:05+08:00）

v6单对仿真已给出真实几何证据：actor根参考距离0.3850m，官方contact_point(0)参考距离0.22005m，near_target恢复通过；双分支初始完整状态最大差0。该对仍MEASURED_FAIL：true press实际下移37.73mm，真实新contact/approach成立，但低于保留的0.7×65mm=45.5mm；alternative raise planner失败/仅1帧，独立validator positive0/1。原始证据 training/press_motion_20261027/deployment/readback_309edeaef21b4c9b95b49ad0f05b503a.json。保持失败，不称PASS，不生成训练READY。

此前我把“先单对PASS”加成整批采集前置；这里撤掉这项自加的调度门槛。参考点修复已实测正确，而一对专家失败只说明这一对不收录，不说明其它候选都失败。按既有第二动词授权，NEW v6仍仅同40个私有候选、同plan b300aeb...，完整有限采集继续；旧v5在pair边界退出、保留全部失败与未执行清单。源选择依据实际NEW RUN_PLAN/代码SHA，不要求pilot PASS。原位移/contact/距离阈值不变，候选数量不扩、不新增训练臂；最终仅真实合格示范进数据，整批零有效则FAILED。转运/归并守候改为显式识别唯一活动新批，避免旧批停止事件误跳过新数据。该决定先于新数据结果，并不是放宽成功判据。

官方FORE独立探索已恢复：H203 16:15:15Z FS正式进程2030509，r3 supervisor2030492/controller2030493/runner2030508，TRAINING_RUNNING。FM/AUX与FS50已完成状态保留；新CPU队列只修正“无compute+公共锁可取时低显存残留<=128MiB”的资源判定，不改训练源码/argv/5000预算。GPU0–3启动FS，GPU4/5/7原FM整任务继续，GPU6别人作业未动。证据 transfers/fore_official_v15_smoke_pack_20261027/c3dbaf4469394bc49cf15f4123496f55_fullqueue_r3.json。


## 本轮持续任务交接完成（2026-10-28T00:29:46+08:00）

主线最新实况：E3已5000更新、checkpoint scalar5000/EXIT0，中转已实际TRANSFERRING。E4 smoke50已16:25:43Z验收COMPLETE（EXIT0），正式explore_e4_swappref_s42于16:25:52Z RUNNING，runner3887721；同一原队列自动衔接，未改变训练配方。H204最后行为快照16:21:35Z：E2 E0 86/160、E2整任务38/160（28成功）、桥整任务66/160（51成功）；桥gate16:23:59Z随后67/160，仍WAIT_COMPLETE。全部未完整的行为结果继续只作进度，不当最终增益或触发s43。

数据采集更新：旧v5 press→raise批正常退役时15候选已执行，其中5对被生成器判为实测通过、25未执行，故此前“2/40、0有效”只代表16:06快照，不是旧批最终全零。旧成功/失败/未执行原记录全保留；这些5对不直接发布新数据READY。统一参考点的NEW v6同40候选批实际运行：keeper2790190、collector2791290、sim2791296，RUN_PLAN绑定b300aeb...计划和2f1f6007...生成器；原pilot MEASURED_FAIL保持，不阻止其它场景采集，批末按实际独立验证结果决定是否有可训练示范。回执 training/press_motion_20261027/deployment/readback_52a5fb214ccc4433b5ac9fca12ec1f7f.json。

最终反向交接已16:28:36Z实际上线：transfers/press_return_r2_20261027/deployment/27c9dc87f95f4428a7c76a46d7a6999d.json；PCcontroller1025751/keeper1025752，H204inotify2815573，hello=true、received2、无error、ACTIVE+WAIT_EXPORT、0字节（新数据未闭批，尚未开始传输）。唯一活动来源为collection_press_raise_contactpoint_20261027_v1，实际RUN_PLAN与generatorSHA绑定；旧v1停批产生的EXPORT_FAILURE_EXHAUSTED和旧input FAILED原样保留，未污染新入口。

A100最终接收器为training/press_finalize_20261027/finalize_press_r2.py，sharedPY supervisor3884279/worker3884336、runtime_r2 WAIT_INPUT；只消费training/press_private_20261027/PRESS_PACK_RECEIVED_R2.json，独立验证唯一ACTIVE源、完整40终态、原判据、私有seed和E0零重叠，再复用原packer本地归并82800帧。数据ready后由已运行的bridge_s43有限训练后继按E4结束/数据优先/完整整任务门槛调度；完成checkpoint由已运行followup handoff与H204有限评测队列接手。没有把等待、活进程或pilot当训练数据/行为结果。所有链路已实际守候，无需下次会话人工接线；未来真实生成失败或评测失败仍如实记录，不承诺一定产出正结果。

本轮未新增第二版结构训练。CPU草案、换手grasp分解、其余动词分项、原步骤下降与全部motion负差均已记录。后续报告统一六项，同机基线配对，原s42探索与s43确认边界不变。


## GPT 全现象审查与夜间链路中断披露（2026-10-28T09:56:49+08:00）

用户要求查看现在全部实验现象。本次重新读完整原始归档、配对报告、A100 checkpoint标量/退出码与PC状态，完整报告为 `docs/EXPERIMENT_REVIEW_20261028.md`；数据汇总 `validation/status_20261028/current_review/root/VERIFIED_COMPLETED_COHORTS.json`，包含来源SHA与逐任务CSV。没有修改训练/评测源码、协议、预算或启动新臂。

新增披露：桥arm82→94/102的12个净改善全部来自grasp65→77/85，hover17/17两边天花板；motion90→77/290、其余31→24/116、原步骤618→608/638均下降。其余动词20→20/20、1→0/18、7→4/58、3→0/20全部列出。旧push两seed抓→推+25.57pp成立，但s42仍104/174落入neither；整任务407→439/640净增32中，按任务净差分解clock/bell贡献25，hammer/handover/pill为负。旧CFG完整160场应报104→85（−11.875pp），7任务点估计下降1持平；步骤正信号仍保留。PCC正式双seed负结论不变。旧ckNCE忽略455→370/598但正确motion45→50/290，统计口径与原分母分开记录。

训练：同机普通FM和E1–E4实际saved_step均5000/EXIT0；E3今天02:12完整到H20，E4今天04:48退出、04:57队列确认完成。同步第4000步E4 FM=.0021对baseline .0012、grad=.2929对.1261，不能说主FM完全保留；行为仍待评测。三项后继baseline_s43/bridge_s43/press均未启动。

运行失败必须更正上轮“全部守候可持续”的预期：09:45实读PC，桥gate今天00:35:58因H204连续SSH超时STOPPED_ERROR；A100最后73/160为00:32旧快照，不能当当前进度。E4在07:40:39转运TRANSPORT失败、MANUAL_RECOVERY_REQUIRED，校验8,049,415,487/12,440,187,144bytes（约64.7%）。09:44–09:48 A100-3八卡均0MiB/0util/无compute。后继等待缺失的完整bridge gate与press数据，不是E4仍在训练。没有绕过用户设定的完整160场门槛开s43。

H203/H204现有已认证通道连纯hostname都超时，已排除大文件读取这一解释；当前H20逐卡、桥完整整任务、E2–E4行为、新CFG复测、FORE三臂最新结果、新press最终有效对数均UNKNOWN。不能写成这些实验失败，也不能拿旧partial代替。FORE旧FM54/76仅前几个任务；FS最后真启动于昨夜00:15。press实际备用方向press→raise，对应直接监督18条；58条raise→press是迁移。A100接收标记/合并数据不存在，finalizer仍WAIT_INPUT；新数据验收与E0动作阈值不同，报告已说明。

用户连接恢复请求已发出；A100↔PC可访问，PC→H203/4需要恢复已有登录通道。恢复后先取回已运行结果并恢复原有有界转运/结果回传，再沿原授权执行后继；不额外增加科学开训门槛。原始失败/partial/旧批次均保留，未commit/push。


## GPT 接收10:20决策并恢复执行（2026-10-28T10:22:04+08:00）

用户转达Claude从H20原始文件读到的新完整结果，并要求沿最新决策继续。本次先按明确授权固定调度次序baseline_s43→bridge_s43→press；只停止了无训练子进程的旧CPU守候（精确PID与start ticks核对），保存旧状态，未改冻结训练源码/RELEASE。回执 `validation/status_20261028/recovery_1020/TRAINING_ORDER_PREPARED.json`。桥原始完整capsule回读后通过既有点估计gate即恢复50步冒烟→fresh5000，不新增p值/CI门槛。

本次信息更新：Claude读到桥109/160、E2 111/160、E3 94/160、CFG99/160，同机基线112；FORE104/105/103，press→raise30/40有效。本记录此刻以用户转达的Claude回读为来源，GPT直接原始回读回执随后追加。上轮UNKNOWN只表示GPT未取回，并非远端无结果；执行上未及时恢复gate导致空闲，需纠正。

已并行恢复E4缺块续传与既有评测、press唯一v6返回与归并、H204完整六项报告/CFG统计、FORE完整原始结果。E2/E3按用户决定结束当前探索不微调；FORE该已测简化方案结束，不外推为所有未来预测方法无效。

基线E0另组noise rep1只评测、独立label，不覆盖rep0；s43双方按同两组noise做E0。共同基线偏高是可检验解释，不应把三个共享同一对照的下降当三个独立复现；也不能用较低rep替换较高rep制造方法增益。新rep不是s43开训前置。第二版结构暂不训练。


## GPT 已取回完整结果、s43已启动、E0独立噪声复测已开（2026-10-28T10:40:36+08:00）

原始正文成功路径为冻结Transfer.capture复用现有canonical SSH master，足够正文超时与drain；短hostname探测不能代表原始数据通道可用性。无需新登录已取回桥/E2/E3完整six报告、CFG本轮六项、FORE480条原始结果；入口 `validation/status_20261028/recovery_1020/FINAL_DATA_INDEX.json`，更新报告 `docs/EXPERIMENT_UPDATE_20261028_1020.md`。

同机完整六项（arm102,obj90,push174,remaining116,step638,whole160）：baseline 82/86/59/31/618/112；桥94/84/53/24/608/109；E2 82/88/55/29/606/111；E3 82/87/59/32/604/94；CFG83/87/77/30/616/99。CFG push+10.34pp、29赢11输、CI[3.33,17.58]pp；whole−8.125pp、14赢27输、CI[−16.25,0]pp。正跟随与整任务代价一起保留；E4未评不判负。逐任务/逐动词已补齐：桥handover15→10而pill17→20；E3主要净损失clock−9/ranking−7/handover−6。

桥完整原始gate独立复算：112→109/160、15赢18输，key/seed/lang/protocol一致，PASS；`RAW_GATE_INSTALLED.json`绑定capsule SHA479e0bd0...98d3，已经安装原H204_GATE。此前10:23:45已根据本轮用户明确授权先启动baseline43 smoke50，runner4159384/native4159385；来源当时如实记review，不伪造rawgate，现已补齐原始证据。顺序baseline43→bridge43→press固定，freshB0/5000和原配方不变。当前仍正常数据初始化，未声称smoke已完成。

E0 rep1发现旧replicate参数未接入step_noise，已新增薄worker保留rep0逐位一致、rep1独立namespace20261028；16组CPU核对通过。H204 GPU0–3实际跑s42 baseline rep1，8shard噪声凭据齐，首回读1/160。CPU监控继承旧identity局部变量bug，正以既有fixed pool的新薄入口接管，保留active worker3949640/launcher3949655。s43双方也排rep1，rep0不改；baseline-only rep1仅诊断噪声，不替换较高rep0，不把评测rep当训练seed。

FORE FM104/AUX105/FS103完整，同160场/seed/lang/execute/replicate，480源SHA一致；FS−AUX10赢12输、−1.25pp，原有限队列21:59Z已COMPLETE，不新开臂。press真实闭批30/40，唯一v6 manifest SHA66bb2906...b05，179,849,035 bytes，旧event watcher漏闭批导致WAIT_EXPORT；返回恢复遇PC→A100元数据污染/超时，准备沿已认证A100主动pull回同一批，仍完整ACK/SHA验证。E4独立续传已进入AUDIT_EXISTING，保留原8.049GB，rep1部署故障不再阻塞它；旧E4原评测pool健康WAIT_CHECKPOINT。

02:38Z新增不同故障：本机127.0.0.1:22022监听消失，A100→PC Connection refused。该故障发生在主要原始结果成功回读之后，不能改写成结果未完成；远端已启动评测/传输不因此自动死亡。已向用户给出仅恢复A100→电脑反向口的命令。press主动pull和rep1监控接管各准备有限本地守候，端口恢复自动续行，不等待另一场会话；后续实际回执再记，不把CPU准备当部署完成。


## GPT s43冒烟通过并进入正式训练（2026-10-28T10:50:15+08:00）

baseline43 smoke50已在02:45:15Z通过：保存TrainState.step=50，EXIT0，可解析指标有限；stdout缺行异常原件保留，以已有标量验收器核实，没有新加门槛或重训。02:45:20Z正式fresh B0/5000开始，runner4172170，当前初始化。次序仍baseline43→bridge43→press，原始bridge gate已PASS。证据：training/bridge_s43_20261027/runtime/jobs/motiona100_20261027_v2_push_s43_smoke50/attempt0/COMPLETION.json。

H204 baseline s42 E0独立噪声rep1已17/160；新CPU keeper3978834/controller3978836接管成功，原worker/launcher保留。s43双方rep1已排队等checkpoint。当前不以复测结果作为开训前置，也不覆盖rep0。

数据恢复仍有实际故障，不能写成全部恢复：E4旧8.049GB已复核，但02:42前未新增传输字节，源ACK和远端接收失败。正在把源读取改为A100主动供给PC缺块缓存，沿用原H20分块SHA与promotion。press同一闭批已在PC缓存完整，第一次A100回传接近完整但短约147KB、严格验收失败，后续空流失败原件保留，正修复边界/通道恢复，不接受短文件。22022曾消失后恢复；已完成的实验结果不会因链路波动退回“未知”。

完整报告更新docs/EXPERIMENT_UPDATE_20261028_1020.md，包含CFG同机抓→推+10.34pp与整任务−8.125pp、逐任务/逐动词、共同基线假说、分母覆盖。当前换物体90是适用距离代理子集，motion290是判定器支持子集，不能扩大结论。


## GPT 回传实际恢复、传输初判更正及完整统计补充（2026-10-28T10:55:45+08:00）

press返回已全部完成：179,849,035/179,849,035 bytes，经原receiver assemble/verify及全tar清单核验；PRESS_PACK_RECEIVED_R2.json=PASS。更正10:50初判“大文件短约147KB”：该文件实际tar179,701,760 bytes+129字节footer，body与footer全部匹配源SHA；147,275 bytes是另一个RAW JSON文件，不是tar丢尾。旧失败实为SSH最终退出255。复用完整tar，新的nonce ACK读取PC缓存全SHA证明并补齐RAW JSON，未重发180MB，也未跳过校验。证据LEGACY_FRAGMENT_AUDIT.json、PRESS_RETURN_COMPLETE.json、cached_ack_evidence。独立raw验证已过，现进入本地pack_job4177394。30有效对按最新授权接收，55不作门槛；clock10有效/10失败，bell20有效，得到60段/800新帧（旧push8845新帧），合并预计83600帧/1687段。监督量差异保留，不因数据少新增开训门槛。

E4真实恢复：旧sender在退出前新增606,063,553 bytes已提交；新A100主动源首块268,435,456 bytes于02:54:07Z获H204原CHUNK_RECEIVED、SHA一致、ok=true；后续chunk2自动请求并继续发送。旧writer在FETCH源边界精确退役，原staging保留；PC keeper1371678/controller1371679、A100 keeper4176634/feeder4175010有限守候。首块源exit0而SSH尾端255的异常原件保留，通过PC全SHA独立复核及H204原ACK确认实际成功，不能把心跳替代进度，也不因退出异常丢弃完整字节。完整checkpoint仍未到齐，E4原E0/E1池待正式promotion自动执行。

科学补充：E3抓→推59→59有21赢21输，E2为18赢22输；是改善和退化相抵，不是行为完全不动。两者arm0赢0输。CFG p=.00643来自174逐步骤行（116场景）的符号检验，场景bootstrap CI[3.33,17.58]pp才是聚类不确定性描述；不误称训练seed级证据，也不把桥后来明确的−5pp门槛倒写成CFG原始预注册规则。按当前保性能目标CFG不晋级。

正式baseline43已于10:45:20启动fresh5000，后接bridge43、press；截至本记录仍正常初始化，未声称已开始优化步。H204独立noise rep1在推进；当前执行快照EXECUTION_UPDATE_1057.json。无新训练臂、无commit/push。


## GPT press有限数据终态（2026-10-28T03:20:51.504158+00:00）

<!-- press-return-terminal-20261028-ack-r1 -->

press数据已完成独立验证、归并和全文件SHA，PRESS_PRIORITY=READY；实际30/40有效对，press→raise，新增800帧/60段，合并83600帧/1687段；seed最小200000、E0重叠0。原目标55及25对短缺如实保留，不作门槛。数据路径 `/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cf_demos/dev8_ep0_29_plus_push_press_20261027_v1`；READY入口 `training/bridge_s43_20261027/PRESS_PRIORITY.json`。训练顺序仍baseline43→bridge43→press，本观察器未启动训练。


## GPT 下午完整结果与接续恢复（2026-10-28T16:26:11+08:00）

本轮H204共享fore-remote回读原报告、1161份原JSON及逐行数据/SHA，未新开SSH登录或GPU统计。E4最终六项100/102、86/90、51/174、29/116、613/638、76/160；motion80/290。整任务112→76，−22.5pp，11赢47输，场景CI[−31.25,−14.375]pp，7/8任务下降，abort0；换手18赢0输。E4配置按Claude15:30决定放下，不微调；不是没有改变语言行为，而是其收益无法抵偿完整执行代价。完整报告docs/EXPERIMENT_UPDATE_20261028_1613.md，原件索引update_0813/results/FINAL_INDEX.json。

基线rep1：arm82→82(0/0)、object86→86(1/1)、push59→61(26/24)、remaining31→28(5/8)、motion90→89(31/32)、step618→615(10/13)。push场景差值CI[−6.11,+9.64]pp，motion[−5.40,+4.86]pp。基线仅高3不能解释全部方法差，但不能据一次复评宣布噪声已排除。对rep1敏感性比较，桥step−1.10pp CI[−2.62,+0.45]，E2−1.41pp CI[−3.43,+0.47]，E3−1.72pp CI[−3.39,0]；它不是原方法rep0共享噪声对照，不替换rep0。不把±4–6pp设成通用的新筛选门槛。

CPU偏置：旧v2→v2+push同174原grasp条件，push代理s42 12→13、s43 13→15，CI均跨0；原grasp159→154、154→152。handover s43代理4→9/40，原grasp36→31，新增代理5条恰与grasp丢失同key。未见全局大规模误推但保留局部风险；冻结判据是位移+grasp未达代理，不宣称实际接触推检测，且没有grasp→press，误按仍不可判。源和统计见update_0813/bias/BIAS_AND_PRESS_REPORT.json。

训练baseline43与bridge43均savedstep5000/EXIT0；press15:41北京正式开始，08:24日志约1120/5000，八GPU98–99%。数据30对/800新帧，MixtureDataset精确索引期望1600/733049≈0.2183%总样本、5000×64约698次新帧抽样；原v2已有press796帧，不能称首次学press。只记录曝光，不改当前预算、数据权重或门槛。

s43行为在08:18原始回读确未开始：旧后继handoff988901停MANUAL_RECOVERY_REQUIRED/models为空，未交付已完成ckpt。已按原授权恢复base43→bridge43→press：新PC keeper1600995/controller1600996通过fore-run共享管道实际启动，08:22首256MiB源ACK/SHA通过，目的ACK继续核对。s43两侧E0r0/r1及标准整任务均优先于press，CPU薄入口仅改优先级，未停止活跃GPUworker/改评测协议。实际交付收据后续追加，不声称已开s43评测。

后续建议仅为proposal：先确认桥s43；下一批方法优先动作位置条件桥v2（相同数据/FM/初始化/预算，单改条件路径），之后一个低数据比例的匹配比较，再考虑变体整任务价值。不要因E4负结果概括所有loss无效，也不要提前把桥s42单点写成确认主结论。CPU草案可用，未启动或注册新训练；press后原有限训练队列退出。


## 16:26执行更新

s43 baseline的首两个256MiB大块已在08:23:12/08:24:49Z获H204原接收ACK与SHA一致。08:25:33Z已验证536,967,240 bytes，第三块自动继续；完整双段吞吐约2.39–2.76MB/s，按此速度首个checkpoint尚需约70–85分钟加全SHA/promotion时间。尚未开始s43行为评测，不能把小块ACK说成模型已到位。A100有限观察PID140860、PC keeper1600995/controller1600996，H204原rep0/E1 keeper939249与rep1 keeper939251接续；完整交付/评测/失败事件写入G4。


## 从已获得的跟随能力转向整任务成功率：候选路线（2026-10-28T08:55:03+00:00）

用户询问是否可以在已完成的部分能力之上继续提高成功率。本轮只读审计旧原始结果并核实公开原论文，未新增GPU评测/训练、未改当前队列。阶段目标可依次为“跟随提高且执行保持”与“执行提高且跟随保持”，不要求每次改动两指标同时增加，但最终不能以牺牲其中一项冒充整体改善。

最直接已有线索：旧官方B0/30000、相同完整8任务160场、scene key/seed/lang/step_limit/checkpoint/variant/denoise10/horizon50均匹配，exec25 103→exec10 119/160，31赢15输，场景CI[1.875,18.75]pp，逐行exact p=.02590。推理调用2211→5017约2.27倍，物理动作预算相同但推理算力不相同。7任务上升1下降（bell14→13）。证据validation/status_20261028/success_routes_audit/EXEC10_B0_PAIRED.json。不能把旧+10pp直接加到新桥；建议新基线与桥各测exec10，与各自已有exec25构成执行协议×模型比较，单独记录计算成本。尚未注册或启动这些新桥作业。

第二条未回答的问题是完整状态驱动子任务执行。+0.76pp来自E0专家步骤起点task623→step628/658，非整任务oracle拆分；不能据此否定完整闭环。若做，双方同oracle计划与当前状态阶段规则，不能用专家时间轴、未来状态或重置到专家轨迹；任务目标及手/物体约束同时成立才算变体任务成功。

第三条偏向提高模型本身：从私有训练场景的真实自主执行经验学习正确纠错动作或任务回报。当前CF多为专家起点配对，不覆盖所有策略偏离状态。G2的+6只对应旧B0某时点一次换噪声（另一时点4、两者oracle可救10），不是所有恢复训练的上限。FORE当前实现和旧检查器best-of-N没有稳健完整任务增益，不重复包装。

已核实的一手文献：Physical Intelligence RECAP使用示范、纠错和自主经验回报改善策略，https://www.pi.website/blog/pistar06 。Q-VGM原文Sec5.3/Table2在其十个RoboTwin2任务、pi0.5/14维qpos设定报告76.4%→87.2%，使用固定自主rollout buffer训练critic、把价值梯度转为action expert的velocity更新；这是作者报告，不是本项目复现或可预期增幅：https://arxiv.org/html/2606.08015v1 。它们为成功率导向post-training提供参考，不声称这是本项目原创。

若试回报训练，先少数任务/s42探索，用seed>=200000且排除现评测场景的新buffer；终态任务成功作为真实信号，变体任务还必须满足指令约束，保留原FM/CF监督防止丢失既有能力。同批数据的成功轨迹普通FM自训练可作为最小对照，后续再比较普通底座与语言桥使用相同回报训练的差别。只训练分类/预测辅助头不能自动当成策略提升。当前只是候选建议，未新增训练授权。


## 条件桥主线开发与第一版确认结果（2026-10-29T09:49:53+08:00）

用户问条件桥能否作为idea继续调参找到best case，并要求不要把研究再次缩为消融。本轮只读取原始评测/现有代码与CPU草案，并核实相关工作；没有改变原确认标准或新开训练。

最新s43完整原件回读：rep0基线→桥 arm85→83/102，object81→89/90，push84→70/174，remaining29→26/116，step606→609/638，标准整任务108→110/160。rep1 arm85→84/102，object85→87/90，push83→61/174，remaining31→24/116，step614→611/638。两rep arm均负；原预定“s43单独正”FAIL。s42+43仅rep0 arm净10/204=4.902pp；若s43内先平均则跨seed均值5.147pp，但仍有s43负，不可因临界汇总方式改变而宣布通过。s43两rep push均负（rep1−12.64pp，sceneCI[−20.34,−5.08]pp）。

整任务s42 112→109、s43 108→110，合计220→219/320，点估计−0.3125pp。不是整体成功率严重下降；核心问题是细粒度增益跨seed/类别不稳，motion损失。handover两seed都少成功5/20，整体接近掩盖局部退化，需保留。原步骤在s43 rep0变好、rep1略降，不能称跨seed恒定退化。完整证据保存validation/status_20261029/bridge_idea_review/。

研究立场：第一版未确认不等于禁止开发新的完整版本；可以选择条件桥作为候选主线继续优化，但不能把当前v1写成已复现主方法。best case定义为开发集选出的配置，随后固定配置读新的留出场景/确认种子；不选择最有利seed/任务/评测rep作为最终结论，旧v1 FAIL保留。当前E0已多次查看，可用于开发分析，后续新方法的最终测试需与调参区分。

优先顺序应为完整方法开发→主效果比较→最少必要消融，不以消融代替方法有效性。候选开发先少量语言增量强度/学习率工作点，再实现已有位置调制v2；若需要另外尝试上下文门控，作为另一完整候选，不一开始与新数据/新loss/执行10步全部混合。v1 α=0不是原FM，因为主干已共同训练。位置j不同于flow时间t，也不等于真实任务阶段；现v1 pooled语言hidden已带观测上下文，不能说新门控首次引入视觉。

主实验要比较相同CF数据/初始化/预算/执行协议下完整方法与普通FM的指令跟随，以及同样步骤计划下的变体任务完整成功；标准任务保留执行能力约束。低数据/留出组合用于验证方法价值，不要求一开始铺全部矩阵。先按探索档50步冒烟后s42找信号，确认阶段再扩种子；不新增诊断前置。结构仍须有完整行为收益，alpha调参本身不是新颖性证明。

相关工作已核原文APT（https://arxiv.org/abs/2606.12366）及作者仓库：其action expert预训练后以门控注入语言，说明“语言门控/条件归一化”本身已有背景；我们的贡献若成立应落在具体动作级条件接口、细粒度可控性及完整任务/泛化收益，而不能仅以增加语言通道断言首创。


## GPT 对10月29日主线review的分析与已授权执行（2026-10-29T09:58:22+08:00）

用户转达Claude的主线纠偏、三个修改的理由，以及已批准E4降权、条件桥第二版、训练丢10%指令三个s42/5000探索。接受此授权，不再重复请示；新有限批次顺序按G4最新决策为E4权重0.02→指令drop0.10→动作位置桥v2。训练启动由唯一队列负责人完成，50步真实冒烟正常后fresh B0/5000；本条写入时正在准备新入口，尚无新训练完成证据。保持同v2+push数据、CF .25、batch64、optimizer/EMA，不加入press新数据，不改旧冻结源码。drop和v2只有实际实现/测试/服务器接入READY后才可注册有效命令，不能把草案算作可运行队列。

研究判断：赞同从“独立提高标准成功率的办法”转回完整方法与变体任务。主命题应写成待检验假设：相同状态和任务目标下，策略能按细粒度指令选择不同的正确执行路径；新增方法在相同CF数据下，比普通FM更稳定地满足指令并完成任务。数据效应与方法额外价值是两层问题；一开始把完整方法和最强匹配普通FM比较，再用已有ctrl显示数据作用，后续只补解释有效部件所需的消融。消融可以支持归因，不能取代完整方法主效果；变体整任务是本项目最缺的价值证据，但并非任何科学idea唯一合法证据。

时效更正：s43已经完整评测，不是“待评”。换手s42基线82→桥94/102，s43 rep0 85→83、rep1 85→84，原确认FAIL。s43 grasp→push84→70、83→61，两个rep负；whole108→110，s42whole112→109，合计220→219/320。桥v1目前是保整体执行、细粒度效应不稳定的探索候选，不能作为已复现的结构贡献。handover两seed均少5/20应单独保留。基线push s42 59/174而s43 84/174，训练seed差较大，比较必须匹配自己的同seed基线；不能选表现最好的seed当方法结果。一次评测总分接近不能推出单条动作低噪声或通用“±1”界限。

三个修改均合理可试，但review给出的病因不能当已证实机制：
- E4旧版换手82→100/102、whole112→76/160。这证明能改变行为且代价大，不证明它是“最对的方向”。降低pref权重0.1→0.02是在测试是否存在跟随增益和技能保持兼顾的工作点；0.02不是理论保证，FM/梯度升高只是干扰线索。旧版已有reference和SFT锚点，不能把再次加入这些包装成新修改。
- CFG训练10%指令drop让无语言分支获得明确训练，与经典CFG的条件/无条件联合训练思想一致（Ho & Salimans, https://arxiv.org/abs/2207.12598）。当前模型是否受空指令分布偏移影响是合理解释，不是已证明唯一原因；强guidance本身也可能产生控制代价。该checkpoint至少以scale=1普通采样及已有1.5设置比较，必要时1.2作为开发点，记录额外双分支调用；训练前后和推理两因素不可混淆。drop应只去语言，保留图像/proprio和相同规范tokenization。
- 桥v2按动作位置调制能提供比全局向量更细的控制自由度，值得实现。旧网络即使条件向量相同，动作token仍有位置编码/不同输入/attention，已经能输出时变动作，故不能断言“v1对整段一视同仁所以motion失败”。v2用相同CF和FM，独立检验额外自由度是否有行为价值；块内位置不是真实任务阶段，不能使用未来专家分岔点。

方法贡献不预设必须把三者全加起来。先让候选各成为可运行完整版本，在同一个开发面板挑整体更好的配方；若两项互补才测试组合。降权、标准CFG dropout、语言门控本身都有既有基础，不能仅凭拼接声称新颖（APT https://arxiv.org/abs/2606.12366；Diffusion-DPO https://arxiv.org/abs/2311.12908）。与本项目数据/动作条件接口相结合的具体设计、相同数据下的完整行为收益和泛化才是可成立的贡献。文献边界不作探索前置阻塞。

变体整任务现在开始从草案落地，独立NEW runner：先hammer/pillbottle固定4scene/任务、standard和swap，当前物理状态oracle切步骤，过程无专家回放/重置/未来轨迹。所有模型同controller、指令模板、动作预算；最终成功=原目标达成且指定手实际完成关键操作。原目标成功、手约束成功、交集分别报告，避免把“听了但没做完”或“做完但没听”混成一个原因。expert完整链报告可达性基准，规划失败不等于物理不可行，不能称数学上限；保留全部固定场景与专家可行子集。先小面板把完整路径跑起来，再扩面；不是先堆新诊断门槛。

执行10步仍是低优先部署因素，现有B0正信号不保证所有模型都有效。真实经验训练本轮不做，理由是集中已批准主线，不能声称已证明“一月前必然做不完”。探索可以调参，但开发集最佳配置和最终测试分开，保留所有版本/失败，不把不断查看过的同一面板当未见测试。

新鲜状态证据：validation/status_20261029/review_claude_0955/VERIFIED_STATUS.json。北京时间09:55–09:56 A1003/H204八卡均空；press已于10月28日17:46:55完成5000，E0/E1均160场完成。press六项83/102、87/90、72/174、42/116、608/638、102/160；press→raise1→10/18，reverse raise→press7→5；whole112→102、15赢25输、CI[-14.375,+1.875]pp。这是被新增示范覆盖动词的单seed正信号及整任务代价，既非“press仍在训练”，也非已经无代价成功。exec10和variant此前均未开始，本轮variant实现由独立agent推进。


### 本批探索读数与不扩大的范围（2026-10-29T10:04:21+08:00，新结果产生前）

E4降权主要检验旧换手正信号能否与原任务保持兼容；同时看motion/原步骤及变体完整成功，不能因旧版arm100/102就默认完整方向已成。CFG-drop checkpoint普通采样(scale1)和引导(scale1.5)都要评，区分drop训练和guidance；强度1.2若做只属开发点。位置桥v2按Claude新规则相对同机FM看motion两个rep的平均/合计差（同一批场景，不把rep当独立训练seed）≥+5pp，且原步骤/标准整任务点估计下降≤5pp；相对v1“修复损伤”另报，不替代对FM的正增益。所有探索晋级均不等于已证统计非劣或论文确认。

变体固定16episode prototype是两任务各4场的standard/swap，主要先验证完整流程和方向，不把这个小面板直接宣称正式主表有统计结论。全任务主要比较固定同数据FM与完整候选，ctrl展示CF数据贡献；开发后冻结配置再扩固定未用测试场景。可以寻找best case工作点，不挑最好seed/评测rep。

新E4与旧E4仅pref权重差，额外8对/16positive分支曝光、4policy+4reference前向不变；相对普通FM则额外曝光和计算仍须披露，不称总FLOPs严格相等。若产生主信号，再补足归因需要的最小对照，不提前把整个工作扩大成消融矩阵。

A100新有限守候北京时间10:02启动，E4.02真实smoke50 native PID603964、runner603963、keeper603920；当前初始化，尚非50步通过。旧E4 formal真实4小时22分55秒，降权计算路径相同，预计约4.4小时加本轮冒烟/交付，不能按每臂统一两小时承诺全批6–7小时。后两配置及变体runner正在准备实际运行验收，不将代码存在冒充模型已测。


### 三个新候选落实与变体测试的首个实测反馈（2026-10-29T10:13:47+08:00）

新批次training/exploration_round2_20261029/：E4降权正在独立smoke50初始化（keeper603920/controller603921/native603964，10:02启动），同SFT/reference/数据仅pref .1→.02，之后由有限队列fresh5000。CFG_READY与BRIDGE_READY、BRIDGE_SERVER_READY已实际发布PASS并经根代理回读，两个新variant不再只是方案。CFG原生Tokenizer边界做10%独立RNG drop，保留相同float64归一化state量化，drop0与原loss误差0、空prompt保FM仅mask逐行check辅助误差0；额外mask明确记录，不伪称所有辅助数值完全一样。v2私有Gemma真正接入[B,H,D]逐位置adaRMS，tiny模型zero-init FM+check及采样误差0、位置梯度非零、完整权重树恢复校验通过，3B+SigLIP完整velocity的eval_shape为[1,50,32]。后者是CPU抽象形状验收，不是已加载3B权重或GPU冒烟通过。原模型/源码未改，两者依序由唯一队列做各自50步→fresh5000。

变体NEW runner已在H204 GPU0真实启动。首个hammer标准手专家完整执行成功，实际抓取/抬起/敲击归属和原goal一致。初版固定16专家全部结束、0技术错误：hammer标准4成功，swap4规划失败；后者与旧“换手grasp可行”不冲突，完整链比单步更难，且规划失败仍不代表物理不可能。pillbottle8场均原goal成功，但初版手归属UNKNOWN；查trace确认瓶子真实接触+抬升+搬运时实际夹爪开度约.725–.731，固定closed<=.70把宽物体真抓取拒绝。此问题还影响oracle phase，不能只离线改分数。根代理审读指出后已实证，diagnostic原件保留。

r3修成相对初始实际开度的闭合变化+真实接触/关键抬升搬运，不把.70拟合成.75；另一手轻碰已有持物不冒领关键操作。新增12个必要CPU规则检查通过，独立manifest_r3、validation/variant_task_20261029_r3从头运行固定16专家及三个模型；不混合旧r2不同controller的科学结果。旧UNKNOWN不作0成功，不据旧失效裁判宣称专家上限。物理记录外新增少量逐阶段RGB/proprio供检查，非新增盲审门槛。接管只针对自己的variant CPU/worker，在当前episode落盘边界进行，不碰其它作业。实际持久接管/PID回执随后由执行agent记录。

主线的研究含义：现有E4/CFG已显示语言作用可以被放大，难点是这种作用能否形成正确且能持续完成任务的动作。新方法开发目标是在保留原执行能力附近，满足更多细粒度变体要求。寻找这样的参数/结构工作点是正常开发；“最大单列跟随率”不是best case。三种候选不必全部叠加，先比较完整可用配方。必要消融用于解释已观察到的主收益，不占据开发/主验证之前的关键路径。


## GPT落实用户三项明确接续指令（2026-10-29T10:28:11+08:00）

已读Claude10:40授权并以用户本轮明确指令执行：新增motiona100_20261029_v2_push_press_s43，顺序E4降权→press43→CFGdrop10→bridgepos。press43同已完成press42数据/代码/配方，只改seed/name；freshB0/30000、50步冒烟→5000。Root独立核PRESS43_CPU_ACCEPTANCE，native argv仅2处seed/name差异；DATA_READY sha04a134283cfe75b4c0df255a7897d7adb51b8c3a52873a37f1bc957908909870，83600帧/1687段。已运行的旧调度器内存不动态读plan，因此NEW train_queue_r2/plan_r2做真实安全接管，02:26:30Z只退出自身CPU keeper/controller；原E4 runner603963/native603964同身份/argv/锁未重启。新keeper616734/controller616735的state execution_order已真实显示四臂。E4当前在XLA编译（02:22–25 constant-fold/slow compile），尚未50步完成，不再描述成仅数据加载。

H204另一个独立有限队列正在落实四项已明确授权评测：同机FM基线s42/s43标准整任务独立noise rep1各160；FM s42与桥s42 execute10各160。保持相同checkpoint/scene/lang/物理步预算，rep1真正进入eae_run.noise熵（[42,scene_seed,episode,call,1]），execute10则保留rep0采样熵，仅改变每次执行长度。新名字，不覆盖旧结果，避开GPU0变体及其它公共锁。此记录尚不宣称四项已启动，真实部署/首worker回执随后追加。

变体r3专家已16/16有效完成：hammer原手4/4联合成功，换手0/4（四场均实际用指定手grasp/lift，最后strike primitive规划失败）；pillbottle原手4/4、换手4/4。无技术错误/unknown。报告会逐任务×原/换手列任务完成、指定手实际抓取抬起、最终完整手约束联合成功，保留原完整key_actions与逐阶段事件，不能把‘敲击计划失败’说成没有用指定手。三模型manifest含ctrl(s3B_ctrl_5k_g8)、同机FM push42、桥42；02:25时ctrl6/16正在GPU0跑，其余自动接续。固定全场景和预先专家成功子集分别报告；专家为实测可行性参照，规划失败不代表物理不可能。

接受10:40中的口径更正：标准整任务使用原任务指令，只检验原能力是否受损；细粒度跟随能否带来新的任务收益，要看变体整任务，不能从press标准任务−6.25pp直接推断这种收益不存在。press43确认条件原文保留，原步骤/标准任务按各seed和合并同时报告；s42既有−6.25pp不会因后来pooling而被改写成每个seed都≤5pp。此处无新增开训门槛。


## GPT：13:45原始回读，变体首批完整结果及补评反常现象

<!-- status-readback-20261029-1345 -->

快照05:44–05:45Z，读实际A100/PC/H204原件，不把链路缓存当新结果。统一完整报告 `validation/status_20261029/update_1345/RESULTS.md`；原始来源、SHA与完整逐任务表在variant/supplemental/train_transfer三个子目录。本轮只读结果和新增报告，未改队列、协议、训练代码，未加训练。

变体r3固定64场全部于03:50Z完成，0技术错误/unknown。换手8场G/H/联合：ctrl7/0/0，普通FM(v2+push)4/7/4，桥v1为2/6/2；原手8场联合ctrl8、FM6、桥5。锤击换手联合ctrl0/4、FM3/4、桥2/4；药瓶换手ctrl0/4、FM1/4、桥0/4。第一项主线观察：CF模型确实把部分指令跟随转成变体任务收益，ctrl照习惯完成目标但没有听换手要求；桥在此小面板没有胜过FM，且瓶子长链执行仍有代价。8场景、单训练seed的原型不冒称正式总体结论。H沿用之前TASK_REPORT_THREE_COLUMNS定义，所有64条联合结果与raw constrained_success相同。

专家锤击原手G/H/联合4/4、4/4、4/4，换手0/4、4/4、0/4；药瓶原/换手均三列4/4。专家4个换手锤击均抓起后primitive规划失败，FM仍做成3场，桥做成2场；实测专家不是物理上界。主表保留固定全集，不能用专家成功子集删除模型真正成功的场景。

基线标准整任务补评尚未满160。固定13:44快照同场景rep0→rep1：s42 n143为107→93(16赢30输)，s43 n136为96→87(16赢25输)。执行25→10：FM n135为103→88(13赢28输)，桥n71为54→53(9赢10输)。FM完整handover15→5/20；桥尚未进入handover，不从目前接近持平推出最终保持。当前权重身份/服务参数匹配，12个抽样初始机器人状态精确一致；首帧RGB/物体几何未保存、GPU并发有差别，因此不能把下降全部归因于纯噪声。保留反常现象并继续完成原面板，不用结果反向改评测。

既有桥v1确认仍未通过：s42换手82→94/102；s43两次85→83、85→84。s43换物体81→89/90是次要正信号；motion113→96/290为负，标准任务108→110/160。不能挑seed或次要面板改写换手主确认。新bridgepos另立配方尚无行为结果。

新E4.02实际约3490/5000、2.8–2.9s/步、8卡98–99%、无异常，预计北京15:00完成训练。顺序E4.02→press43→CFGdrop10→bridgepos不变；后面12项新模型E0/E1全部等checkpoint，0项新行为结果。中转及四项补评守护健康。当前H204 GPU0在有限变体完成后空闲、GPU1–7执行四项补评；A1003八卡持续训练。


## GPT：18:05恢复后新鲜结果，E4降权恢复信号与640场补评完成

<!-- status-readback-20261029-1805-restored -->

用户问最新结果后，先发现本机CURRENT停在09:17Z，旧共享pipe已EOF；未把缓存冒充当前结果。用户说明现有连接已建立后，实证22022新listener和PC原Host下已认证masters；PCuptime/boot_id表明约09:20Z重启，原共享IPC及交付keeper已不存在。保留旧ledger，人工执行一代替换：A100 v3、PC新broker，复用既有H20master且ProxyCommand=false禁止回退认证。实际读到sh-xi608与H204 hostname；新代次A100→PC、PC→H204、PC→A100各一条管道，无自动重新认证循环。训练和H20评测未重启。恢复回执transfers/ssh_pipe_pool_20261028/recovery_20261029_1805/。

E4.02新鲜行为：18:05 E1完成67/160，逐相同key/scene/seed/lang/预算配对FM50、旧E4(.1)34、新E4(.02)48。降权对旧18赢4输，+20.90pp、场景CI[+8.96,+32.84]；对FM仍−2.99pp、CI[−14.96,+8.96]。这是减轻执行损伤的探索性证据，不是已证明能力超过FM。后3个任务尚0场，handover仅3/20，不从前半场推全160。E0只73有效共同scene、4任务，冻结六面板arm41→41/41、obj47→47/51、push26→18/74、其余motion25→25/73、原步骤304→305/315。arm当前基线已天花板；push负向照报。完整source与统计validation/status_20261029/update_1800/review/FRESH_REPORT.md。

四项补评已全640场完成、error0/retry0，有限队列于09:25:22Z正常结束。标准FM noise rep1：s42 112→99/160，−8.125pp CI[−16.875,0]；s43 108→103/160，−3.125pp CI[−11.25,+5.625]。不得因rep1低而切换有利基线；仍按登记的匹配replicate比较。两次偏低不能未经证明都归因于采样噪声，已知协议/机器人抽样状态一致，旧首帧RGB缺失、GPU并发不同的限制保留。

执行25→10步：FM112→106/160，−3.75pp；桥109→113/160，+2.50pp。exec10同设置桥比FM+4.375pp，24赢17输，CI[−3.125,+11.875]，正方向尚未确认。handover FM15→5、桥10→7/20；stapler FM6→13、桥6→16/20；不能统一宣称缩块更好。推理请求成本FM2.705倍、桥2.467倍；这属于执行设置，不替代方法主表。原冻结函数从1120份原始结果重算5项比较，全部CI逐值一致，详见update_1800/supplemental/SUMMARY.md。

训练：E4.02 14:59完成5000，16:57交付后评测持续；press43 17:29完成5000；CFGdrop50 17:53通过并进入fresh5000；bridgepos等待。PC明确恢复代次keeper41168/41170，保留E4 COMPLETE不重传，两个sourcewatch hello且error=null，press43 18:09源manifest12,440,187,535B READY，18:09:27首源ACK、18:09:28首H20 CHUNK_RECEIVED真实成功，后续权重继续传。总观察按PID出生身份替换为833232，CURRENT_R3/原CURRENT已指真实恢复代次，训练和活评测未中断。

变体64场没有新增/改判，固定换手8场联合仍ctrl0/FM4/桥2。研究动作维持批准队列，不因部分E4恢复或exec10点估计宣布条件桥/偏好主方法成立，也不据partial负向取消实验。统一报告validation/status_20261029/update_1800/RESULTS.md，原始旧缓存与UNKNOWN判断归档保留。


## GPT：10月30日09:39–09:45回读，E4完整结果与中转背压修复

<!-- status-readback-20261030-0945-credit-recovery -->

用户说明已有连接并问当前实验。实查A100全部四臂5000/TrainState保存/EXIT0：E4.02昨14:59、press43昨17:29、CFGdrop昨20:01、位置桥昨22:29完成，无NaN/OOM。A1008卡空闲是有限训练队列已完成，不是训练卡住。旧CURRENT停昨18:29；实际交付press43只有2,438,190,237/12,440,187,535B、CFG0、桥v2未开始，不能把旧缓存说成今晨全已评。

E4.02在H204其实昨19:10完成E0、19:27完成E1，今天恢复后取回991份来源字节/SHA。FM/旧E4.1/新E4.02完整六项：arm82/100/84（n102），obj86/86/86（n90），push59/51/60（n174），其余motion31/29/28（n116），原步骤618/613/619（n638），whole112/76/110（n160）；全部motion90/80/88（n290）。0评测错误。新对旧whole42赢8输、+21.25pp CI[13.125,29.375]；新对FM18赢20输、−1.25pp CI[−8.75,6.25]。因此降权恢复执行，却也基本丢掉原换手优势，当前没有稳定超过FM的能力增益。昨日半程push26→18的负向不能继续当最终结论：完整是59→60。所有324 trivial排除键一致，冻结helper/source不变。

真实阻塞在共享管道：一个RPC停读stdin时全局队列put阻塞；receiver在heartbeat路径同步等待stdin写锁会停止stdout读取。PC H204 master15173实际wchan=pipe_write，pool stdout积压52,452/65,536B，24个pending耗尽。只按PID+startticks停止故障PC broker39037，保留master/现有GPU/全部块，原master随即-O check+新命令成功，不重新认证。独立candidate_backpressure_20261030实现输入credit、隔离输出队列、断开/超时释放、独立keepalive、17槽容纳16data+EOF；15项CPU PASS，真实8MiB双向SHA一致，3并发状态请求在传输结束前返回。NEW broker621743部署于旧目录之外，旧ledger/raw保留，未改训练/eval冻结源。

PC有限交付恢复代次credit_v2_20261030T014147Z：先press，再CFG/bridge，原E4 COMPLETE不重复；无旧receiver、producer锁安全。09:45:02.746845首个新增256MiB大块H204实际SHA通过，累计2,706,625,693B，旧2.438GB已验证块均复用，下一块自动继续。并行状态查询开始约0.8–1.2s，active0–1，不再24槽堵塞；首ACK后另有3分钟有限观察，回执train_transfer/recovered_credit_health。该背压故障使原“今天上午/中午全齐”预测失效，不继续承诺旧ETA。

真实资源：H2048卡每卡约76GB/100%，占卡PID3445517–3445524在容器/proc不可见，归属未证，绝不signal。H203也8卡约72GB/95–100%，不同GPU UUID无交集，外部PID同样不可见。GPU6及外部任务未碰。三个原H204评测控制器活、无running、WAIT_CHECKPOINT；retire_h204a/b身份保护不阻派发。目前等待权重与可用卡，不是卡着一个已完成E4worker。H203最低环境在，但本轮CP指定路径缺失，不能直接迁评。

已读Claude18:30、19:50新决策。变体扩面、screen2/100pt冻结清单、FM42 800场、CFG43只评测目前没有新实现/部署证据，全部列为待执行，不当已有数据。19:50覆盖后的筛选是原160+新screen2 160；旧同scene rep1保留作采样参照。当前新E4只有原160，不宣称320门槛已通过。另更正：CFG59→77/174为+18次、+10.34pp，不是+18pp；99–112两次观察范围不是CI，不能直接据此豁免press/CFG对匹配基线的差值或宣布旧环境系统性不利。保留旧比较与不确定性，不挑有利rep。

统一报告validation/status_20261030/update_0930/RESULTS.md；原始结果results/FRESH_REPORT.md、资源H203_RESOURCE_SUMMARY、cfg/SUMMARY、训练与交付train_transfer/SUMMARY、连接pipe_recovery/及candidate CPU_ACCEPTANCE/LIVE_VALIDATION均有原始回执。本轮无新增训练、无commit/push、无重跑已完成评测。


<!-- status-readback-20261030-0949-recovery-accepted -->
### 2026-10-30 09:49 北京：共享管道恢复验收完成

首个新增256MiB目的端SHA ACK后观察201秒，13组并行PC/H20-4/池状态查询全部返回，无超时或24槽堆积，H20-4活跃命令0–1。press43已验2,975,061,149/12,440,187,535B（23.9%），复用原2.438GB不重传，有限交付继续；CFGdrop10、桥v2仍待交付。未新登录、未改训练、未触碰外部GPU进程。H20-3/4卡占用仍是后续评测限制。结果和恢复证据：validation/status_20261030/update_0930/RESULTS.md，train_transfer/RECOVERY_RESULT.json。


## GPT 执行回执：A100同批评测启动与只追加结果总账（2026-10-30 10:34 北京）

<!-- gpt-execution-20261030-a100-eval-keepall -->

已执行用户转达的 `claude-decision-20261030-a100-eval-keepall`，本轮只评测、不训练。A100-3开跑前nvidia实际8张A100-SXM4-80GB、各81920MiB，compute-apps为空；A100-2/H20-1/2及未知GPU进程未触碰。H20-4回读仍8卡占用且新权重未全齐，故同组模型与基线全部在A100-3新批 `a100_round2_20261030_v1` 跑，旧H20结果单列。

**真实冒烟与正式状态**：FM s42原hammer episode0的整任务、E0各1场完成，0技术错误；整任务1/1成功仅为技术冒烟，不作为方法效果。02:26:05Z技术验收后正式启动；每job固定1GPU、1策略服务、2sim、OMP8，均setsid/nohup，有限队列结束即停。GPU0监控开始较晚，SMOKE_ACCEPTANCE中的32MiB仅是该窗口最大值，并非whole真实峰值，已另留SMOKE_MEMORY_OBSERVATION_NOTE；root早先实际观察whole11257MiB、E014049MiB，正式动态使用也保留，不改原回执。

02:33:39Z root独立回读7个正式服务均ready、仿真worker在运行，尚未有完整160场新结果：

| A100-3卡 | 当前用途 |
|---|---|
|0|press s43 E0 rep0|
|1|press s43 E0 rep1|
|2|FM s43 E0 rep0|
|3|FM s43 E0 rep1|
|4|CFGdrop10普通采样 E0 rep0|
|5|CFGdrop10普通采样 E0 rep1|
|6|CFGdrop10 + CFG1.5 E0 rep0|
|7|新私有场景专家资格生成|

新注册共31项：2冒烟、14 E0、14整任务（各case original160/screen2 160）、FM42 main_rest480。优先级a press/FM43→b丢指令/桥v2/FM42→c CFGs43→d480；manifest未好先跑E0，READY后a组whole优先下个空槽，b组尚未启动的baseline优先。CPU r2 keeper1280858/controller1280860/reporter1280861替换仅旧CPU守候，7个已启动runner未重启；孤儿attempt按精确身份采纳或保留中断后新名重试，失败不覆盖。全链入口 `eval/a100_eval_20261030/CURRENT.json`，活动keeper是runtime/keeper_r2.json；旧keeper.json是历史原件，不再据其陈旧心跳推断当前状态。

**新场景**：同原20场的稳定setup、checked_expert_rollout、plan_success且goal成功规则；原20 seed/字幕原样保留。训练/评测禁止集合审计含50份官方ZIP seed.txt的2500训练episode、原CF240scene、合并1687段、5998历史评测结果及旧private/variant；未解析来源0，新候选与禁止集合重叠0。只用新私有seed30000000+分任务范围，绝不按模型表现筛场景。GPU7有限专家生成keeper1271030/controller1271031已启动；10:33时hammer26接受、1专家拒绝、0技术错误。目标640新合格场景全部完成后才冻结每任务100场的MANIFEST+SHA+READY；现在尚未冻结，不声称已得到800场。原件和所有拒绝/技术重试保留。

**总账**：新建docs/RESULTS_LEDGER.md，10:33核验286条结果/状态/更正事件（不是286个完整实验），hash链与Markdown覆盖PASS。覆盖68个本地结果目录、58份历史训练启动收据、全部指定方法及旧无效协议、失败/中止/诊断。动态append已实际收到两smoke完成记录；后续终态自动采集六面板/逐动词、整任务n与success、同批配对，original+screen2齐后输出320配对CI，FM42三组齐后输出800及逐任务Wilson95%CI。报告异步CPU运行，不阻GPU补位。系统Python缺NumPy已在terminal helper通过无GPU重执行到既有openpi环境解决；真实smoke指标1/1入账，CPU六面板依赖+配对统计小合同通过（REPORT_DEPENDENCY_ACCEPTANCE）。原生step_eval.py/eae_launch.py未改。新来源包络含机器/批次/实际job/原始SHA，原结果字节不动。

**ctrl s43**：checkpoint实际TrainState5000、完成回执在，与ctrl42主要配方一致，可作第二训练seed，不必重训；源码diffSHA不同和历史日志NUL缺行如实记。随后单次H20补查又找回ctrl43、ctrlPCC43完整160场E0，以及ctrl43标准整任务H20-3 rep0=99/160、rep1=107/160（206/320）。这些已有结果已追加，旧“未找到”行不删；其旧报告比较基线是ctrl42，不冒称s43匹配方法比较。其余6个历史G4臂本次H204未找到行为run/报告，不能说因此在所有机器都未评，也不当负结果；cf10离线方向诊断与行为评测分开。

**旧中转保留**：02:25单次只读确认press43已校验6,429,400,476/12,440,187,535B、SEND_DEST继续，CFG/bridge等待同一producer，error=null。本轮未停旧中转；A100评测不等它。

实证：validation/a100_eval_20261030/ROOT_RUNNING_RECEIPT.json；eval/a100_eval_20261030/ACTUAL_RUNNING_R2.json、CPU_ACCEPTANCE_R2.json、H20_FALLBACK_CHECK.json；eval/scene_manifest_20261029_100pt/runtime/LIVE_STARTUP.json；validation/results_ledger_20261030/。结果保留规则也写入本目录AGENTS.md，便于后续会话继续遵守。


<!-- gpt-execution-20261030-a100-reporter-final -->
### 10月30日10:35 北京补记：最终CPU报告守候代次

修复最后一项报告入队与controller完成之间的确定竞争：NEW reporter_r2在确认终态时重新枚举任务全集，所有已入队报告都完成或留下终态失败回执后才退出。只替换CPU keeper和空闲reporter，controller1280860及7个GPU runner不动；最终keeper1295716、reporter1295726，active_keeper为runtime/keeper_r3.json。CURRENT.json已指新路径，旧指针另存，前一段keeper_r2数字作为历史快照保留。14个正式sim在02:34:50Z实际均为rollout；无技术错误。REPORTER_FINAL_TAKEOVER.json留完整身份和源码SHA。总账10:33的286条快照已通过核验，后续RUNNING/COMPLETE仍自动追加，不把事件数当完整实验数。补查旧行为的更正来源为validation/results_ledger_20261030/behavior_followup/FINDINGS.md，原8项缺源分析原样保留。


## GPT 最新结果核验与调度更正（2026-10-31 09:55 北京）

<!-- gpt-results-20261031-0955 -->

实查时间 2026-10-31T01:55:50.649201+00:00；原始A100结果与现有认证H20通道均回读。完整报告：validation/status_20261031/update_0917/RESULTS.md，历史全现象research_audit/REPORT.md，最新配对results_audit/SUMMARY.md。

科学结果：press43直接press→raise两rep为FM0→8/18、1→5/18，专家SHA/起点/字幕/预算一致；H20复核同样结果。H20同机抓→推84→68/174、83→74/174，因此直接新能力改善伴随旧push损失。A100首attempt原160标准任务FM112→press95，−10.625pp、12赢29输、配对CI[-18.125,-3.125]pp，p=.011508；新screen2中FM109/160，press仍在跑，320正式门槛尚未齐，不能提前晋级。重复的FM102/108、press98/102都保留，固定首attempt不挑最佳。

历史结论不再沿用过时的“桥v1已有效”：s42 arm82→94/102，s43两rep85→83、85→84，确认失败；s43物体次要正信号和motion代价都保留，两个seed标准任务220→219/320。E4降权whole76→110/160但arm100→84（FM112/160、82/102），恢复执行但优势基本消失。E2无净收益、E3伤whole、PCC负结果、旧CFG局部跟随提升伴随whole损失、FORE104/105/103、exec10有升有降、变体换手联合ctrl0/FM4/桥2（各8），全部写入报告。CF/push直接监督仍是最稳定收益；不宣称所有结构或损失普遍无效，新桥v2与drop训练CFG待完整对照。

执行问题及修复：旧controller把setsid/nohup→Python argv切换误认退出，未等native EXIT即FAILED重试；4个whole其实有结果。NEW controller_r3/keeper_r4通过9CPU检查并接管，只精确停止旧CPUkeeper/controller及5组错误重复（17PID），首attempt0与原reporter保留。01:55Z回读10 COMPLETE（7E0+3whole）、7 RUNNING、0FAILED/RETRY_PENDING。五空槽已给FM42 original、FM42 screen2、drop普通original、dropCFGoriginal、桥v2original；GPU1继续press43 screen2，GPU3继续FM42E0r0；GPU7空闲。新whole当时在服务初始化，不冒称已出成绩。收据runtime_audit/R3_RUNNING_VERIFIED.json、POST_RECONCILE_HEARTBEAT.json。旧FAILED不删，总账追加技术更正第330行。

E0配对技术事实：旧e0_b0_dev8只129场expert.pkl存在，缺hammer20+ranking11；后者独立重生成，press hammer15又专家3次失败，少3步。历史A100完整分母本来106/97/180/118/658，H20跳4场后102/90/174/116/638，不能仅因分母差异就全部判无效。直接press18条均在已共享clock/bell，不受此故障影响；其余完整表不能盲目配对。未开始E0暂技术hold、整任务继续；新独立统一专家缓存CPU准备中，不修改旧源/step_eval/eae_launch。

H20新模型不是“未知/未到”：09:52真实读取press两个E0完整；CFGdrop plain93/160、CFGdrop+CFG123/160、桥v2 122/160，后三者仍部分结果。H20重复只跨机复核不替换A100登记主判定。旧预计结束时间受本次重复调度及E0补配对影响，不继续当承诺。新增4项CFGs42/变体扩面/480分片的Claude11:20补充仍未部署，保持待执行，不能报完成。无新增训练。


### 09:56 补记：新统一专家缓存CPU准备完成

`eval/e0_expert_panel_20261031_v1` 已独立冻结160份：129旧源+31最早FM43r0补源，目标SHA逐个与源及FM43r0一致，740步/1131有限成功joint paths，源场景seed/字幕与步骤元数据核对通过，MANIFEST SHA `2b0bce9f210ef7f9569fbe053d87c075ac435424c5de10d3fdee47e9fb5d8154`。这仅为CPU准备与既有来源核验，不是新GPU重放或已解除E0 hold；后续新评测需显式绑定该源，旧重生成的31场结果不能自动变成有效配对。README与CPU_VALIDATION保留限制。


<!-- gpt-fourtweaks-20261031-d-standard-fixed -->
## GPT 执行补充 2026-10-31 11:56 北京：D 的用户确认与四项接续

用户已明确选择：**标准数据保持 75%；press 示范采样减半，剩余份额给原有 CF 数据**。这覆盖 Claude 10:40 D 配方中“还给标准数据”的文字；FM43 与 press43 原来就都是 75%，不增加标准占比。D 名字、seed43、5000步、初始化、push份额保持既定。完整733049索引路由：标准549787→549787，原CF163972→164772，push17690→17690，press1600→800；所有800个press帧保留，减少重复曝光，不截断轨迹。

原生 loader 的320000个返回样本标签审计（未解码图片；真实GPU冒烟另记录）如下：

| 数据源 | FM43 | press43 | D standard_fixed |
|---|---:|---:|---:|
| 标准 | 74.9228125% | 74.9228125% | 74.9228125% |
| 原CF | 22.66125% | 22.448125% | 22.55125% |
| push | 2.4159375% | 2.4259375% | 2.4259375% |
| press | 0% | 0.203125% | 0.10000% |

证据：validation/four_tweaks_20261031/SOURCE_ROUTING_AUDIT.json、SOURCE_ROUTING_STANDARD_FIXED.json。整路由press严格减半；有限采样650→320的随机偏差不冒充比例没减半。C/D代码已通过13项CPU合同，尚未GPU冒烟或正式训练；READY.json与training/four_tweaks_20261031/RELEASE.json冻结清单。C保留原E4的B0偏好reference，另外增加FM42冻结教师，保持项只对原任务指令、执行14维计算，同x_t/t/noise。不是把B0 reference偷偷换成FM。50步冒烟及100倍数量级条件照旧。

A插值CPU生成已运行，I1的α0/1写盘回读逐叶SHA一致，首个α0.3已落盘。α0真实服务已经返回有限50×14动作；与原FM的同请求同噪声零差异及全部6服务验收尚在进行，不提前写PASS。eval/four_tweaks_20261031/admit_interp.py只在全部生成与服务验收PASS后追加新批次。除6插值+4端点，增加E4w0.02同批基准E0+whole，用来真实检验相对低权重的取舍边界，不能直接混用旧H20 84/102、110/160。第一阶段共22个job。A/B的选定方法和各自基线均补rep1/screen2，避免用不同噪声或场景的基线替代。

A100新E0固定160场专家缓存已由controller_r4/runner_r3/launch_r3接入，禁止缺缓存后自行重规划。旧129共享场保留，31场补测后组成新只读视图；旧结果不覆盖。CPU报告器report_pipeline.py已经实际生成首份FM43固定缓存报告。所有新对照必须同机同批同rep；新完整A100分母106/97/180/118/658与旧H20跳4场后的分母不同，报告显式标注。

变体整任务扩面在A100 GPU7实际开跑：6个单臂任务×10场×原手/换手；排除必须多手的handover和ranking，按任务定义预先排除。第一尝试沿用H20 Vulkan路径导致渲染技术失败，全部原件留在validation/variant_expand_20261031；新r2使用A100原生环境，在validation/variant_expand_20261031_r2运行。当前已观察到hammer/clock/bell六个原手/换手专家结果，无技术异常；这仍是部分专家可行性参考，不是完整模型结果或物理上限。报告任务完成、指定手关键动作、两者联合三列。

B的H20有限扫描部署和A→C→D自动接续正在完成；本段不把代码已写当作远端进程已启动。C只有A第一阶段结果到齐并释放全部8卡后才跑；GPU7变体扩面优先，不中断正在跑的评测。所有科学失败、技术失败和重试原件继续保留。


<!-- gpt-variant-20261031-goal-r3 -->
### 2026-10-31 11:59 北京：变体专家冒烟发现并修正成功判据的原手绑定

原生 click_bell / click_alarmclock 的 load_actors 把 check_arm_function 绑定为“物体原来同侧的手闭合”。r2 专家 bell 换手已发生按钮接触，但原生 goal 为 false；这不能据此判换手物理不可行。r2未运行任何模型策略，全部专家原件保留，GOAL_PREDICATE_CORRECTION_STOP.json记录按身份停止的3个自有PID。

新 r3 仅在独立变体 worker 内换用手无关的点击任务目标：按钮 XY/Z 几何阈值不变，接触按钮的那只夹爪必须闭合；不把 requested_arm 送入这个目标判定。指定手执行仍独立为第二列，二者联合为第三列。原生 habitual-hand goal 额外记录为 native_original_goal_success，四个搬运/敲击任务目标不变。这样不能靠闭合另一只无关手，替张开的接触手骗过目标。goal_r3.py的7项CPU合同通过，真实GPU六任务冒烟正在进行，尚不声称新整表完成。

另两个专家换手在 choose_grasp_pose 返回 (None,None) 时触发原生Action断言。新worker只把这个明确的“无可行抓取候选”记为 plan_failed；其他异常仍为technical_error。保留原断言记录，不把规划失败当物理不可能。

当前入口 eval/variant_expand_20261031/ACTIVE.json → validation/variant_expand_20261031_r3；manifest_r3.json SHA 71edb16023289ef2e31e9062ea668b13be302e0cf7f24ae100739fcb28678b6e。新batch a100_variant_20261031_v3，固定场景/模型/预算不因结果改变。supervisor2269158已启动，GPU7仍专用于变体主线。r1 renderer失败、r2判据问题及其部分结果均保留，不混入r3比较。


<!-- gpt-four-tweaks-20261031-running-handoff -->
### 2026-10-31 12:06 北京：四项微调已部署的接续状态

用户D配方保持standard_fixed：标准75%，press曝光减半，余量原CF；不再等待选择。C/D训练实现13项CPU合同PASS，自动接续r3另外13项CPU合同PASS。正式GPU训练尚未开始：当前WAIT_A_ADMISSION；等待插值CPU全部6服务验收并入队，其后第一阶段22项终态、变体有限队列终态、旧评测自然结束、9把训练/公共锁和8卡再次确认空闲，才会C50→C5000→D50→D5000。两训练只各一次，不自动改超参。C/D失败保留后继续；科学无eligible alpha不阻已批准训练。C保留项超过规定尺度则停该臂，不自行改λ。

有限watchdog 2283065、coordinator 2283066已实际运行。最终入口eval/four_tweaks_20261031/followup_watchdog_r3.py；DEPLOYMENT_R3与RELEASE_R3可复核。原report、admission、controller、320汇总及800汇总都纳入死亡进程有限恢复；20分钟心跳过期只报警，不误杀计算。A选择使用同机同批paired共同可评条目；选中alpha和FM的第二阶段暂存，C/D训练终态后释放。独立新revision和源SHA保留全部历史。

B：H20扫描已进入真实rollout，16项FM+8项有前置条件的drop扫描登记。选择器、phase2和带SHA回传A100守候都在运行；断开回传不影响H20继续评测。还没有新的完整CFG效果表。旧Vulkan失败原件保留，不混作科研负结果。

变体r3：12/12技术冒烟通过，6专家执行成功、6规划失败、0技术错误，已自动接完整120场专家可行性参考，然后ctrl/FM/桥/E4.02/FM43/ctrl43。没有模型成绩被拿来选择场景。H列点击任务指“指定手的按钮接触事件”，闭合要求在G；联合列另要求指定手归属，原habitual手的native goal额外留作诊断。完整专家按任务原手/换手报告尚待完成，不用这12场推总体上限。

FM42末尾480场已注册为8个任务×60场，仍deferred，不抢主线；原整480未开跑条目保留并禁用。C/D与后续评测汇总结束后自动解除defer。汇总器最后合并原160+screen2160+480=800，每任务100场，作为基线描述，不能伪称方法效应。

资源实查时间 2026-10-31T04:03:59.714380+00:00（北京时间12:04），不是未来承诺：

| 机器 | GPU | 状态 | 已用显存 | 利用率快照 |
|---|---:|---|---:|---:|
| A100-3 | 0 | FM42 标准 original160 | 19.2 GiB | 100% |
| A100-3 | 1 | press43 新场景 screen2 | 14.9 GiB | 76% |
| A100-3 | 2 | drop 普通采样 标准任务 | 19.0 GiB | 100% |
| A100-3 | 3 | FM42 E0 rep0（旧源部分，后续31场固定源补测） | 13.3 GiB | 3% |
| A100-3 | 4 | drop CFG1.5 标准任务 | 21.4 GiB | 80% |
| A100-3 | 5 | 条件桥v2 标准任务 | 18.9 GiB | 100% |
| A100-3 | 6 | FM42 新场景 screen2 | 18.9 GiB | 73% |
| A100-3 | 7 | 变体整任务r3：完整专家120场 | 13.1 GiB | 0% |
| H20-4 | 0 | 已有GPU进程；旧评测及新CFG扫描继续 | 14.6 GiB | 100% |
| H20-4 | 1 | 已有GPU进程；旧评测及新CFG扫描继续 | 18.5 GiB | 100% |
| H20-4 | 2 | 已有GPU进程；旧评测及新CFG扫描继续 | 18.5 GiB | 100% |
| H20-4 | 3 | 已有GPU进程；旧评测及新CFG扫描继续 | 14.8 GiB | 100% |
| H20-4 | 4 | 已有GPU进程；旧评测及新CFG扫描继续 | 18.5 GiB | 100% |
| H20-4 | 5 | 已有GPU进程；旧评测及新CFG扫描继续 | 18.5 GiB | 60% |
| H20-4 | 6 | 已有GPU进程；旧评测及新CFG扫描继续 | 14.6 GiB | 100% |
| H20-4 | 7 | 已有GPU进程；旧评测及新CFG扫描继续 | 18.5 GiB | 100% |

A100-3实测每卡80GiB，H20-4每卡约140GiB。低瞬时利用率可能在建场景；这些卡都有已知运行链路，不据此抢卡。A100-1/2、H20-1/2/3本轮未调用，不把未检查当空闲。证据validation/four_tweaks_20261031/RESOURCE_SNAPSHOT_1204.json含H20现有认证通道原始回读；未发起新登录。


<!-- gpt-deep-research-craft-support-20261101 -->
### 2026-11-01 19:51 北京：细粒度跟随文献研究与CRAFT目标修复

用户本轮要求实时进度、审查可修复点并深度阅读论文。研究主文 `docs/research_20261101/RESEARCH_SYNTHESIS.md`；逐篇原文核验 `LITERATURE_AUDIT.md`；代码/数据审计 `CRAFT_AUDIT.md`。已核验CRAFT/CAST/CounterAlign/FineART/KI/APT/SAM/CAG/Anchor-Align，以及ECT、FineVLA、SkillNet等；论文已知原子技能重组与我们新verb-object迁移明确区分。原PCC/CFG负结果不撤回，E3不能否定推理实际消费子任务的FineART方案。新研究候选不自动加进当前训练。

发现当前L_skill可只靠18个padding维降低CE（真实14维完全不变：1.386→0.0108）；保存的2000条数据中724有效锚点，543跨步骤，raise→press平均仅7.28帧属于当前步骤。新版本只修辅助目标执行14维/步骤mask/同支持sigma，FM原32维、数据、初始化、batch、训练步数/LR保持。不是旧目标数值等价。独立名 `craft_20261101_obj14_*_s42`；8CPU合同覆盖PASS，新native/serial/staged更新一致，原目标/失败/成功原件都保留。下一步核对动态配方和H20新outbox接续后，替换仍在WAIT_ALL_GPU的旧CPU队列，重新单卡20→8卡50→已批准三段，不跳GPU验收、不新增科研门槛。

19:38实查A100七卡空、GPU7最后ctrl43为82/120；H20-3/4各8卡空。CRAFT未正式训练、无行为结果。FM42/43变体换手joint14/60、16/60，ctrl42为0/60；桥/E4.02各15/60；原手joint ctrl51、FM41/42（各60），执行代价一起保留。H20 CRAFT基线E0双重复完成、E1 screen2=98/160；保留三项CFGwhole已完成且低于同批FM。完整来源validation/research_20261101/live_status/。


### 2026-11-01 19:58 北京：CRAFT obj14 修复链路已实际接续

<!-- gpt-craft-obj14-deployed-20261101 -->

新目标8项CPU合同PASS、41源SHA固定，6种动态配置与原配方逐项比较PASS（除模型类/独立名字及有意修正的辅助目标）。原32维FM、初始化、数据比例、batch、学习率、步数保持。旧空闲WAIT_ALL_GPU队列及其看门狗按UID/argv/PID/start_ticks精确退休；旧20/20通过和OOM等全部原件保留。

新supervisor 3395031、queue 3395041、trainer 3395054，GPU0独立 `smoke20_obj1` 已启动，当前加载/初始化，尚无新目标GPU PASS。GPU7最后ctrl43变体评测继续，没杀任何仿真。试跑通过后等全部8卡空，再做50步，自动S1→完整→瓶颈对照。

H20链路13项CPU合同PASS并实际部署：新中转3393640/3393651，H20 controller248987/keeper197866；现有3项FM基线保持，新方法评测0项。完整4000/9000、对照9000仅在真实权重两端SHA完成后注册同批dev。现在WAIT_CHECKPOINT不等于已完成传输。

完整研究见 `docs/research_20261101/RESEARCH_SYNTHESIS.md` 和 `LITERATURE_AUDIT.md`；本轮修复不含新的技能效果接口/SAM/MoE训练臂。后续候选与当前实验分开，先让修正CRAFT产出行为结果。

收据：`training/craft_20261101_objective_fix/DEPLOYMENT_VERIFIED.json`、`RECIPE_COMPARE.json`；`transfers/craft_objective_20261101/DEPLOYMENT_FINAL.json`。

补充时间更正：上条“19:58北京”是草拟标题误差，实际部署收据为2026-11-01 11:56:18Z（19:56北京）；新试跑实际启动11:54:27Z。进程、状态和验收内容不变，以JSON时间戳为准。


### 2026-11-02 09:30 北京：CRAFT直接8卡试跑已实际启动

<!-- gpt-craft-gpu50-started-20261102 -->

8卡smoke50_gpu1在09:29启动，supervisor3791734、queue3791736、runner3791742、trainer3791743。8卡锁已取得，初始化中，尚未完成更新；不能记成50步通过或正式训练。旧单卡失败保留，本次不再等single重试。

新增逐叶guard已CPU通过：完整目标和FM-only的非零Adam/EMA更新与原路径逐位一致，覆盖8组（输入params/opt/EMA、grads、updates、输出opt/params/EMA）；注入mu NaN准确定位具体路径，上一正常STEP不覆盖。队列CPU验证50失败不进入正式、通过自动三段、OOM才允许原K8回退。41个原源SHA保持，含新模块共46个源SHA固定。

新runtime：training/craft_20261102_gpu_recovery/runtime。旧obj14 H20outbox保持，现有中转和H20 dev控制器健康；旧失败已追加总账。单卡CPU/完整两batch重放并行定位，不阻挡8卡。恢复代码/验证和初始化收据即刻提交GitHub，试跑结果另追加。


### 2026-11-02 10:02 北京：单卡NaN并行诊断结束，根因未定

<!-- gpt-craft-single-nan-diagnosis-20261102 -->

CPU真实小Gemma20步非空叶检查均finite，Adam计数1→20，参数相对初始最大变化2.28e-5。H20-3完整3B两步也均finite：每步56参数叶/3,353,572,115个float32值、56梯度叶、114优化器叶、56 EMA叶；更新前后都有限，无负Adam二阶矩。step2 loss0.42270、grad8.8104、param_norm1806.64453，exit0；01:59:28Z已确认诊断GPU释放。

没有复现原故障，因此不能认定CPU Adam是根因，也不能说已修复原NaN。旧记录仅param_norm=NaN，没有坏叶证据；参数本身非有限和归约异常都应区分。原适配器default_rng未绑定seed且旧batch未保存，本次仅同配方新batch；另有硬件和同步差异。新数据诊断不占训练队列、不阻挡8卡。

H20 attempt1因旧pi0_config缺字段在0步初始化失败；attempt2隔离完整A100源码后完成，原源码/失败均保留。证据training/craft_20261102_nan_diagnosis/AUDIT.md、attempt2/FINAL_LEAF_SUMMARY.json、SOURCE_FREEZE.json。A100当前仍在已授权50步验收，结果另记。


### 2026-11-02 10:11 北京：CRAFT八卡50步通过，自动进入正式S1

<!-- gpt-craft-gpu50-pass-s1-start-20261102 -->

smoke50_gpu1完成50/50、exit0、checkpoint完整保存，564叶/8组每步全部finite，无NONFINITE，无OOM，无K8回退。20秒采样显存峰值每卡约36,887–36,891MiB。10:08正式S1 trainer3817376已启动，CURRENT=RUNNING_s1_gpu1，现仍初始化（不把PID当已完成训练步）。后续自动S1 1000→完整9000→瓶颈对照9000，完整4000即经原SHA中转进入H20 dev。

吞吐更正：STEP真时间戳step10→50=455.309秒/40步，即11.3827秒/步；9000步更新约28.46小时，4000步约12.65小时，另加S1/初始化/编译/传输/评测。原“完整训练约9小时”不能沿用。S1与FM-only对照的吞吐尚未实测，不用完整目标速度硬套。保持批准配方和步数继续，不因估计失准再次停卡。

单卡NaN诊断并行完成但未复现，根因仍未定；不据此宣称CPU Adam已修。所有技术失败/通过记录、逐叶证据和新时间估计都保留入账。主收据 training/craft_20261102_gpu_recovery/SMOKE50_PASS_S1_STARTED.json，独立现场 validation/craft_recovery_20261102/monitor/FINAL_SMOKE50_AND_S1.json。


### 2026-11-02 13:37 北京：Co-VLA 与当前细粒度动作头主线

<!-- gpt-covla-craft-positioning-20261102 -->

用户指出当前方案是新 idea，并要求阅读其 Co-VLA。已核原文 https://arxiv.org/html/2606.20285v1 （III-A/B、IV-D）及 CRAFT https://arxiv.org/html/2610.00524v1 （3、4、5.3、B）。

- Co-VLA 在动作输出层分解共享协调成分与左右臂残差，并配协调监督、LAC；当前瓶颈改的是动作专家接收条件的接口。可以继承“按任务结构组织动作”的研究思路，不将两者混同。
- 当前研究扩展到手臂、对象、动词的步骤命令及完整执行；CRAFT 原设定固定操作顺序，组合变化主要来自实体。更正新颖性边界：原文 Fig.4 已展示执行中改变目标，在线换命令本身不是我们的独有增量。
- 当前代码的技能/状态 query、技能对比、参考状态上的改变/保持框架继承 CRAFT。步骤参考采样、跨动词适配与有效动作支持的修订不等于已证明原创架构；也不能因为基础组件有出处就否定新的研究问题。
- 本项目的研究主张可表述为：让命令中被改变的因素引起正确的行为改变，同时保住其他必要执行能力。当前技能表示尚未显式拆成手臂/对象/动词因子；这种分解只能列为后续候选，不能写成已实现。
- 本次只澄清研究定位，不更改正在运行的 CRAFT 源码、损失、队列或验收，不新开训练。当前候选先完成既定行为检验。


### 2026-11-02 13:57 北京：简单的语言—动作接口主线与文献筛选

<!-- gpt-simple-kv-mainline-20261102 -->

用户要求继续主线，优先 simple，并基于最新CV/NLP/VLA文献筛选。本轮核对14篇主文（含2篇历史机制先例），来源和边界见 `docs/research_20261102/SIMPLE_INTERFACE_LITERATURE.json`，不是穷尽性新颖性证明。

研究问题：改指令后，新语义是否进入KV、动作专家是否实际使用、产生的行为是否朝正确替代动作变化。三者分开；缓存距离/注意力权重/线性探针不能单独证明第三点。Encoded but Not in Control (2610.06235)、How-Level (2610.21251) 与本项目直接相关；qTTT/EASE-TTT支持研究读取接口，不构成机器人有效证据。ControlVLA/IP-Adapter已有条件注意力和零初始化适配，不能称泛化分支结构首创。

只推荐一个简单候选：普通FM动作专家最后一层保留原路径，复用action Q单独读取现有指令token KV，经零初始化W_new加残差。排除模板、状态、padding；仅训W_new约2.1M参数（估算），其余冻结，仍用已有正确CF动作/标准数据与普通FM。与旧桥区别是逐动作token读取完整指令token，而非池化语言全局调制adaRMS；与CFG区别是有正确动作监督的映射，而非条件/空指令相减。没有新损失、第二次VLM编码、额外生成文本，不叠到CRAFT。Gemma Q已有缩放，不可再次缩放；不能同时零初始化W和乘法gate。

限制：W_new不学习新的QK选取规则；文本KV混合视觉；零初始化只保证初始函数相同；单层容量/最终行为需实测。结构的学术价值靠同数据基线以上的跟随与变体整任务结果，不挑test最佳值。此为筛选后的设计建议，未实现/未入队，不阻挡当前CRAFT，不增加开训门槛。

独立KV工具 `eval/craft_kv_20261102/`：6项NumPy合同PASS，真实小Gemma CPU采样与native最大差4.768e-7。首次NumPy/JAX timestep错误保留，修正后端转换后PASS。随机小模型技术验收不是训练checkpoint语义或行为证据。固定观测/噪声/时间，要求相同prompt mask/RoPE位置；同模型逐层patch/revert，完整采样只测14维和共同步骤支持。state/skill 2×2是接线控制；单步速度差不直接当动作方向。

现场：S1已1000步完成，完整阶段STEP=713、finite=True，46份冻结源SHA一致。4000步先H20 dev E0 rep0/rep1再整任务，没启动新GPU诊断。Claude最新审阅的指令长度RoPE漏道和query初始化尺度需披露；既有训练不改，位置平移诊断按其低优先级安排。技术失败/通过原件均入总账。

补充独立代码审阅：复用相同Q/K时，指令内相对注意力不变；新读出等于原指令子集贡献除以该子集总注意力质量，再经新W映射。因此假设是解除不同token组竞争并学习读出，不是重新学会选词。空指令span直接返回零，不做全mask softmax。


### 2026-11-02 14:45 北京：CRAFT信息流教学核验（训练不变）

<!-- gpt-craft-information-flow-explainer-20261102 -->

用户要求详细解释query、KV、位置长度通路、初始化，并绘图。源码核验 `docs/craft_explainer_20261102/SOURCE_AUDIT.json`；详细图 `docs/craft_explainer_20261102/index.html`。本次没有新GPU实验、没有改模型或队列。

两项措辞更正：缺少√2048文字embedding倍率不等于实测query范数或注意力小45倍；query为词表均值加噪声且入层前RMSNorm。状态通路stop-gradient只限辅助项，FM仍训练两组query；共享VLM也非永久冻结状态编码器。

query token是32个可学习2048维槽位，不是attention Q，也不是固定32种技能。每层由query hidden生成Q/K/V；传给动作层的是对应层query KV（18层），非最终query hidden。第一层query KV在读取当前prefix前形成，除K位置外尚无当前场景/指令；后续层开始携带输入信息。动作专家的外部条件只有64query KV，另有50动作自身KV、noisy action与flow time。

query物理上追加在prefix（含padding）的最后，所以序列轴[-32:]精确保留query；物理槽位和RoPE编号不同。令Pc/P0为两前缀有效长度，则skill位置Pc+i、state位置P0+k、action位置Pc+32+j；动作到state的距离含Pc-P0，到skill的距离抵消。64缓存拼接不重编已旋转K，不意味着action从Pc+64开始。长度影响不预先认定无关紧要，仍按现有4000 dev之后的低优先级诊断量化。

现场完整阶段967/9000，finite=True，46冻结源SHA不变。所有原训练规则保持。


### 2026-11-02 20:31 北京：CRAFT运行正常但动作回归误差上升，继续到4000行为节点

<!-- gpt-craft-training-trend-20261102-2026 -->

用户询问最新状态。现场2798/9000，564叶finite，8张A100各约36.9GiB、利用率100%；原trainer3856251继续，控制器接管后心跳正常，46冻结源SHA不变，无当前NaN/OOM证据。此处运行正常不等于优化目标改善。

审计每100步聚合日志：800–1000窗口3点 vs 2300–2700窗口5点，FM均值0.00363→0.01422（约3.9倍），skill CE0.9071→0.5760、skill acc45.1%→69.1%；change0.00670→0.01890，preserve0.00603→0.02624，grad0.2229→1.9612，总loss0.04357→0.07664。技能判别改善与动作拟合/保持误差变大并存，是需要报告的训练风险，不是单batch波动；尚无CRAFT行为结果，不能定性成功/失败。现有规则要求4000 dev判断，故不改配方、不重启、不因该趋势自动停训。

原log含NUL且物理tail是旧进度，已扫描全文Step行；0–500完整指标不可恢复，明确缺失而非补零。来源SHA、全部可恢复行、窗口统计与ETA在 `validation/craft_recovery_20261102/status_20261102_2026/METRICS.json`。

12:28Z通过现有认证通道直读H20-4：8卡空闲，controller248987和keeper197866在线，WAIT_NEXT_CHECKPOINT；同批FM E0 rep0/rep1各80场完成，screen2整任务98/160，CRAFT方法注册数0。A100中转WATCH在线WAIT_CHECKPOINT；4000完整保存后现有outbox接续，优先E0双重复再screen2。

实测11.342秒/步，4000约11-03 00:18北京、9000约16:03，不含保存/传输/评测。H20历史同批E0各约3小时且可并行，故4000生成时间不是行为结果完成时间。本次未启动额外GPU作业。


### 2026-11-02 20:39 北京：用户要求降低FM误差，工程门槛改为留痕继续

<!-- gpt-craft-fm-tuning-lightweight-20261102 -->

用户希望继续调整当前方法以降低FM，随后明确“工程门槛不过时，标记后继续往下跑。拒绝审计过重”。本更新优先于旧规格中的非致命工程硬门槛：记录失败原因/影响后推进，不增加审计或研究前置，不反复请示。执行故障直接修复接续，暂时不可用项保留失败并推进其他独立任务；不把失败或无效产物伪装成通过。已同步本项目AGENTS.md。

首个简单候选已保存 `training/craft_tuning_20261102/AUX03_PLAN.json`：普通FM权重保持1，三个辅助项统一乘0.3，beta0.03→0.009，gamma1→0.3；同一S1起点、数据配方、结构、batch64、9000步预算、学习率全部保持。0.3是探索起点，不是已知最优；先调相对损失力度比全局降LR更直接针对当前取舍。当前只有技能判别改善，尚无行为增益，不能声称只差把FM调低就已证明idea。

方案为独立参数准备，未启动新训练，未修改/重启正在运行的full_gpu1。当前仍先出4000行为结果。FM下降与步骤跟随、标准/变体整任务共同判断；真实14维/padding18维拆分读数可辅助解释，但不作新的开训门槛。损失值本身不能证明辅助梯度支配。


### 2026-11-03 00:28 北京：FM涨幅96.5%来自执行14维，填充维3.5%

<!-- gpt-craft-fm-split-complete-20261103 -->

按用户要求完成同输入拆分：A100-3 CPU，S1/1000 EMA vs full/4000 EMA，16条真实训练配方样本、相同观测/噪声/时间、50帧、train=False。real14 MSE 0.00586053→0.01927268；padding18 MSE 0.00004541→0.00042789。按14/32、18/32加权，总FM 0.00258952→0.00867248；涨幅分别贡献96.46%和3.54%。16/16条都是执行维误差上升，且其增量大于padding。

结论：上涨主要在实际执行维，不能用padding解释。此为小样本EMA速度拟合诊断，不是历史raw训练日志的精确分解，也不等于机械臂毫米精度/成功率下降。当前训练不改、不重启、不因诊断停训。full4000已完整保存，自动中转于16:21:49Z进入TRANSFERRING，现有H20 dev链路继续。

报告`eval/craft_fm_split_20261102/REPORT.md`，完整数值`COMPARISON.json`；两次CPU前向各约6分钟，未占GPU。流式JSONL若有共享盘NUL保留原件并从完整原子result另存恢复版；16行最终结果完整。


### 2026-11-03 11:15 北京：CRAFT4000行为已出，部分跟随增强但执行严重受损

<!-- gpt-craft4000-behavior-20261103 -->

H20-4正式E0 dev80、训练s42、评测rep0/rep1均完成。合计：arm78→97/98(+19.4pp)，object端点99→44/102(−53.9pp)，grasp→push60→85/180(+13.9pp)，remaining25→24/118(−0.85pp，rep−2/+1)，原步骤643→445/658(−30.1pp)，全部motion85→109/298(+8.05pp)。以上是两次噪声重复，非两个训练seed。

剩余动作：hover→grasp20→4/20、press→raise0→0/18、raise→press5→0/60、release→close0→20/20。最后一项10个场景×2rep；同起点原release下CRAFT只有9/20能松开，11/20仍夹紧，因此close20/20并非纯泛化：双命令都对为CRAFT9/20、FM0/20；包含选择性改善与夹紧偏置两部分。

E1截至11:06北京共同119场：FM72、CRAFT28，−36.97pp，10赢54输，0abort/技术失败。即剩余41场全成功，CRAFT最多69/160，低于同批FM98/160至少18.125pp，4000点已不可能通过整任务约束。bell8→10/20局部正向；其余多数完整任务下降。

训练最新7470/9000 finite；6700–7300 FM0.007657（比3400–3600下降41%，仍早期2.11倍）、skill acc85.29%，说明训练后期部分恢复，不能代替9000行为结果。ETA9000今日16:05北京，另加保存/中转/评测。按Claude4000现有规则属于中间情况，继续9000；未停/重启/改配方。详见`validation/craft_recovery_20261102/status_20261103_1104/REPORT.md`。全部正/负/部分/初读记录保留。


### 2026-11-03 14:12 北京：固定研究框架、长期协作规则，以及已批准续跑落实

<!-- gpt-research-framework-and-aux03-20261103 -->

用户要求继续工作、收敛研究问题、拒绝“消融—否定—换方向—重做”的循环，主动教学、直接给出判断、拒绝过重审计。已写入workspace/AGENTS.md和本项目AGENTS.md，详细框架`docs/research_framework_20261103/FRAMEWORK.md`：换命令后正确执行新要求，同时保住原能力；不要求标准任务普遍涨分或所有动作成功率都很高。允许局部成功和失败，旧结论保留，不事后豁免范围内失败。

历史15家族和110条已有三分类已归档`HISTORICAL_EVIDENCE.json`/`HISTORICAL_READOUT.md`。push是已有完整正例：s42抓推18→70/174、E1 194→203/320；s43 28→65/174、213→236/320。各自同机基线，来源主机标签冲突单列。PCC、ckNCE、push、CFG、CRAFT已有旧行为统计，不能说全部缺失；新/旧only/neither互斥，both/unknown附列，旧步骤终态代理不等于旧整任务。E4高权重有强换手信号，不能概括所有损失无效；CFG属于推理方法。

原文核对BAS-VLA及CRAFT见LITERATURE_CHECK.md/json：BAS也有目的地/空间关系/顺序与扰动成功率改善；Other/timeout不能全部称超时或确定根因。CRAFT仍借参考动作在参考状态下监督技能表示，冻结范围需精确说明。新旁路的更新隔离是集中验证的假设；冻结参数不等于旁路启用后行为不变。旧CRAFT还改变瓶颈/初始化/预算，不能当“只变梯度入口”的纯因果对照。新方向限内部旁路和末端残差；训练尚未批准，未实现启动新臂。

**当前执行已落实**：新监管已收养原full trainer3856251/runner3856248，不改现跑源码或参数；顺序full9000→原名control4000→AUX03 9000。control仅截到4000，保留9000 LR日程；AUX03同S1/1000起点，β=.009/γ=.3，其余配方不变。必要CPU配置/注册模拟通过，未重复GPU冒烟。新handoff听full4000/full9000/control4000/aux4000/aux9000，先E0两rep终态再screen2；既有任务不动。部署核验`training/craft_tuning_20261103/DEPLOYMENT_VERIFIED.json`。中转状态今后读`transfers/craft_tuning_20261103/STATE.json`，旧状态已有转交指针。

**补齐CRAFT4000 E1**：14:10北京，最终160场FM98、CRAFT30，−42.5pp，11赢79输；click_bell8→10/20，其余7任务下降。0abort/技术失败。原11:06部分结果保留，最终原件在`validation/craft_recovery_20261102/status_20261103_1410/`。这确认当前版本保持失败，局部跟随正证据继续保留；不据此另开方向。


### 2026-11-04 GPT：最新 idea 复核，保留简单瓶颈主线
<!-- gpt-idea-v2-review-20261104 -->

- 复核时刻 UTC `2026-11-04T03:36:11.055234+00:00`；全文 `validation/idea_review_20261104/REVIEW.md`，含原文文献核对、代码机制核对和 idea 快照。
- 支持继续32+32 query、FM-only候选，完成已批准s43、E1和变体联合执行。A–D/M1–M5不变成新工作矩阵，不为归因问题停止探索。
- E0：control4000 对本批FM，arm78→97/98，push60→94/180，remaining25→50/118；object99→95/102，step643→628/658。剩余动作+25中+20来自release→close；直接夹爪轨迹证明原release/新close两命令同时正确20/20，排除始终夹紧。
- 最新E1(03:29:46Z)：cmdchan已完成，FM96、channel100、shared94，各160。CRAFT共同104场，本批FM58、control63、full9000为21，仍PARTIAL。Claude11:40的63对60使用的是另一批cmddev FM；此处沿用craftdev本批FM，不能混成同一基线。
- 新发现：历史“FM42”实际还有check辅助训练（ck_queries4，nce/progress/done权重各.1，旧日志ck_nce非零）；瓶颈fm_only没有。还有S1后重置优化器和两段LR日程，故文档“只差结构和峰值LR”应改为“简化瓶颈配方比较”。这不新增训练门槛，LR对照仍按用户意见暂缓。
- 2.5%是近似分岔窗口估计，不是全部语言监督占比；state不看文字不保证模型必听命令；当前cmdchan失败不证明所有旁路不可行。full是本项目CRAFT步骤适配版，不能称原CRAFT被否定。
- 原文CRAFT已含双query/KV通路；LangForce也有无LLR和query-only正结果。创新应围绕我们的细粒度命令问题、配对监督、跟随/保持边界，不把已有query结构重新命名为原创。
- 最新资源授权以 `claude-e1-h20-20261104` 为准：s43准备使用H20-4空闲0/1/3/4四卡、fsdp4/batch64；20步通过自动正式训练，既有E1/AUX03不动。实际启动状态由单独记录报告，不在此提前声称已开训。


### 2026-11-04 11:42 北京 GPT：已批准瓶颈 seed43 在 H20-4 启动
<!-- gpt-bottleneck-s43-h20-start-20261104 -->

- 原定GPU0/1/3/4在启动前被新评测占用0/1，未动评测，按“哪里空用哪里”改用GPU3/4/6/7。既有2/5和新0/1评测继续。
- 03:42:32Z：supervisor2974029、controller2974031、durable runner2974037、trainer2974040；当前数据加载初始化，无异常，尚未到第1步。不得把该启动回执写成20步冒烟已通过。
- 使用与评测一致的GPU锁；输出、checkpoint、JAX缓存都在真实共享 `/data/yandong_claude_xfer/fore_eae/`。运行目录 `training/bottleneck_s43_20261104/runtime_h20`。
- CPU配方比对PASS：只换seed/name/S1路径；seed同时作用训练与query初始化。硬件从A100八卡换H20四卡，fsdp4，batch64不变，作为复现硬件差异单列。
- 独立链：同4卡batch64的20步冒烟→S1 1000→FM-only control4000（保持9000步LR日程）；成功自动接续。没有改H20现有pi0.py，也不改AUX03训练源。
- A100-3 AUX03 11:37读数约4860/9000，原PID646692仍在训练；4000 checkpoint按原链路评测。
- 具体入口、CPU diff、部署与启动回执：`training/bottleneck_s43_20261104/`。研究审阅已推GitHub main `496bd16`，本次训练入口另行提交。


### 2026-11-04 12:25 北京 GPT：先等当前实验最终结果，不展开新改法
<!-- gpt-wait-final-results-20261104 -->

用户：“先不管了吧，先看最后的实验结果”。执行：当前已批准训练/评测继续，暂不实施idea文档A–D/M1–M5或新增调参；等结果收齐统一判断。

- 04:22:36Z CRAFT E1：full和control各137/160，三模型共同135场，FM85、control89、full24；PARTIAL，不将点估计当终值。cmdchan终值仍FM96/channel100/shared94，各160。原始快照 `validation/final_results_watch_20261104/042236Z/E1.json`，总账已追加575–577。
- 04:23Z AUX03 STEP.json为5100/9000，finite=true，8卡GPU96–97%，持续训练，无需重启。
- s43真实状态更正：03:42启动后，在03:43:54数据加载时报缺失CF来源JSON，0优化步，未进入S1；不是OOM或NaN。失败回执保留，正在一次补齐craft_data引用的来源JSON，再按同配方重试；不能把旧supervisor RUNNING回执当成训练持续。修复结果另附启动记录。


### 2026-11-04 GPT：s43数据入口修复完成，等待GPU
<!-- gpt-s43-provenance-repaired-wait-gpu-20261104 -->

240份CF来源JSON（8,478,633字节）已补到共享/data，逐文件SHA一致；1627个segment全部CPU读取通过。原失败smoke目录保留，原配方独立retry已由supervisor54289/controller54644排队；04:25Z真实状态WAIT_GPU、0优化步。3/4/6/7卡已有其它进程，未终止任何作业，复用既有两套GPU锁等待空闲。supervisor失败状态现在明确写STOPPED_NEEDS_ATTENTION，防止再把旧RUNNING当实况。README与证据在training/bottleneck_s43_20261104。训练后dev请求的消费者另行补齐，复用现有评测调度器，不增加研究臂。


<!-- gpt-final-s42-e1-aux03-e0-20261104-0924 -->

# 2026-11-04 17:24 北京：s42标准整任务终值与AUX03新E0

|指标|FM42|简化瓶颈4000|AUX03/4000|完整附加目标9000|
|---|---:|---:|---:|---:|
|换手|78/98|97/98|95/98|95/98|
|换物体结束状态|99/102|95/102|80/102|37/102|
|抓→推|60/180|94/180|70/180|102/180|
|其余动作|25/118|50/118|52/118|23/118|
|原步骤|643/658|628/658|593/658|434/658|
|标准整任务|98/160|98/160|已登记，等待GPU|26/160|

E0完整，同80dev场景两次噪声；E1三组完整160场。全部训练seed42，s43尚无行为结果。

- 简化瓶颈s42：步骤跟随提升保留，标准整任务成功数与本批FM相同，逐场25赢25输；差值CI[-9.375,+8.125]pp。报告点数持平，不说已证明5pp统计非劣。
- 完整附加目标9000：26/160，对FM98，9赢81输，下降45pp，执行损伤明确。
- AUX03/4000：其余动作比control仅多2条（raise→press7→9/60）；hover→grasp20/20、press→raise3/18、release→close20/20均与control一致。object少15条、push少24条、原步骤少35条，当前不优于简化瓶颈。
- AUX03相对FM：arm+17.35pp，object−18.63pp，push+5.56pp，remaining+22.88pp，step−7.60pp。保持正负项，不以一个面板替代全局。
- 夹爪直接轨迹：control与AUX03原release曾打开20/20、结束打开20/20；新close全程闭合20/20。不是仅原步骤success代理。脚本未统计首次打开后的每一帧，不写成原release全程持续打开。
- 命令旁路E1终值仍FM96/channel100/shared94，另属cmdchan批次。

## 正在运行与ETA

- H20 s43已结束等待：14:48取得0/1/2/5四卡；重试smoke20完成、数值正常；S1于16:44完成1000步。
- 17:24第二段control为340/4000，fm=.002393、finite=true，近期6.4–6.7秒/步。预计11月4日23:50至11月5日00:20训完并保存，之后已有CPU注册器自动接三模型同批9项E0/E1。
- A100 AUX03在17:21为6677/9000，finite=true，近期11.33秒/步；预计11月5日00:40训完。4000 E0已完成，E1登记后仍等待GPU；9000自动中转并接E0/E1。
- 全批E0+标准E1仍按11月5日晚至11月6日预算，取决于训练后评测排队；不是把午夜训练完成当作最终评测完成。变体整任务不在这批已登记链中。

本次只更新结果，不改正在跑的配方，不增加研究方向。固定证据：REMOTE.json、AUX03_E0.json、AUX03_RELEASE_TRACE.json、S43_TIMING.json；A100快照在父目录A100_STATUS_20261104T092110Z.json。

固定目录validation/final_results_watch_20261104/092101Z/。


## 2026-11-04 19:05 北京：用户批准训练和评测同时扩大，三条等待链已启动
<!-- gpt-scaleup-authorized-and-started-20261104 -->

用户明确回答“训练和评测都扩大”，随后确认新场景和50任务评测规模。延续32技能+32状态query、FM-only主线；s43和AUX03继续，不把s43结果作为扩大准备的门槛。详细方案见 `docs/SCALEUP_20261104.md`。

- 基础数据已经50任务2500轨迹。本次CF扩到16任务（原8+新增8），每任务50个固定私有seed尝试，共800；在3个已有push recipe任务追加最多150个候选。最终可行数等仿真，不提前称800条有效数据/150对成功。保留旧CF，75%标准/25%CF和CF内10.682% motion-pair帧权重保持不变。
- 两条新臂是纯FM原前缀对照和32+32瓶颈，均从B0/30000起，s42，同数据/日程/优化器，各1000+9000步。旧FM带check辅助项的问题本批已消除；总5000只作进度/恢复，主比较固定总10000。
- E1为50任务×20新场景=1000/模型；E0为24任务×20场×2噪声；变体为6任务×20场×原/换手=240/模型，并保留ctrl42参考、两种专家上限及三列判据。无CF的8任务仍属于基础数据，不称全新未见任务。
- 已启动：数据supervisor1304725/controller1304732=WAIT_AUX03_COMPLETE；训练supervisor1333749/controller1333751=WAIT_DATA；评测supervisor1333750/controller1333752=WAIT_MODELS。三个均只在CPU等待；当前GPU仍归AUX03。复用GPU锁，现有作业不杀，drain在阶段间交接；失败保留并写回进度。
- 实测旧CF 80场均值605秒/场，800场8卡理想约16.8小时。新增任务、push和打包计入后，数据准备预算24–48小时；两臂10000步合计约16–20小时（旧FM-only约3秒/步），不含后续大评测。按5场小批动态派发，减少复杂任务占单卡造成的拖尾。数据变多不等于每步成倍变慢，batch仍64。
- CPU配置检查、数据队列六项模拟、训练watchdog有限重启和全部新文件编译通过。GPU仿真/冒烟还未发生，等待状态不能写成正式新训练已开始。
- 证据：`validation/scaleup_20261104/STARTED.json`、`STATUS_AT_DEPLOY.json`、`HISTORICAL_TIME_ESTIMATE.json`、`DEPLOY_CPU_CHECK.json`。所有失败和既有结果保留，本轮没有新增研究方向。


## 2026-11-04 19:39 北京：落实 CF 未见任务主面板、双仿真试验和旧模型提前评测
<!-- gpt-cf-unseen-implemented-20261104 -->

- 按用户决定，当前不接真实 Agent，固定正确命令；E0 测同状态局部响应，变体整任务测连续执行。主线仍是32+32 query、纯FM，不增新训练臂。详细实现见 `docs/SCALEUP_CF_UNSEEN_20261104.md`。
- 已接入非阻塞双仿真测试：AUX03结束后2卡×3任务×2私有seed，同场景跑1/2进程；标签、官方打包段数、state.npy SHA全部一致且吞吐≥1.10倍才选2，否则保留失败自动退回1。800固定场景/160chunk的CPU模拟无遗漏/重复，缓存和日志按lane隔离。真实GPU测试尚未发生，不宣称已加速。
- 只重载等待中的数据controller，新supervisor1351601/controller1351602；训练supervisor1333749不动。A100现有AUX03未中断，本轮快照7361/9000、finite=true。
- 报告代码已实现主16/8分组、旧模型共同CF未见16、逐动词、原步骤及配对场景簇CI。真实曝光纠正：ctrl无CF；FM42/瓶颈42同包实际CF正例覆盖7任务（arm6/object4/motion5），click_alarmclock仅有原步骤。旧16共同面板确实未见CF正例。不能写成三个旧模型都见过原8任务。
- 候选可判数、抽样后可判数、专家followed、未知与不支持分别列；motion现有专家没有逐条可行标签，继续测行为但不伪造可行性。少于30独立项/场景的面板只描述，不挡其它实验。换手5cm还要求指定手比原手移动更多，是响应代理；变体整任务仍须完成任务且用了指定手。
- 扩大A100评测改为先发布支撑数，再评模型；只重载WAIT_MODELS的supervisor1354025/controller1354026。报告用带NumPy的SIM Python在CPU运行，修复原/usr/bin/python3缺NumPy的潜在故障。模型训练配方、10000步主比较、场景和判据不变。
- 旧模型提前评测已部署H20-4并启动：supervisor503227/controller503426；真共享路径 `/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20/`。ctrl42/FM42/瓶颈42均现成；16任务×20新场景×2噪声，先held8，再新增8。至多2张实测空卡，s43待评任务优先；没有新增E1。当前H20全部8卡被原任务占用，新GPU作业数为0，属于已启动等待链，不称新E0已经开跑。远端16文件sha一致、checkpoint可读、CPU import通过。
- Hi Robot、RT-H、YAY Robot原文已核对，均训练并测试语言纠错，不能说它们默认底层听话；我们的研究边界是固定正确命令下的配对响应、跨CF任务迁移和执行保持。出处在 `docs/AGENT_MOTIVATION_PRIMARY_20261104.md`。
- 对Claude二分解读作补充：A涨B不涨说明迁移证据不足，不能直接判定背画面；B涨支持这些CF未见任务的迁移。旧FM对瓶颈为同批初步比较，配方因素由新matched pair控制。

证据：dual_sim_probe/CPU_CHECK.json、QUEUE_RELOADED.json；e0_report_cpu_20261104_attempt2/CPU_CHECK.json；EARLY_EVAL_CPU_CHECKS.json、EARLY_H20_STARTED.json、EARLY_H20_STATUS_AT_START.json。所有路径均位于 validation/scaleup_20261104/，部署回执在 transfers/scaleup_early_20261104/。


## 2026-11-04 22:08 北京：结果实查与s43九项优先级落实
<!-- gpt-results-and-s43-priority-20261104-2200 -->

- 直接读取H20-4原始summary、s43训练STEP、A100 AUX03 STEP：相对19:39汇总新增完整行为结果0。s43在2888/4000，前段1000已完，finite=true，预计约11月5日00:00完成；AUX03在8157/9000，finite=true，约00:40完成。这里是训练结束估计，不是评测结束。
- 本批已完成s42表仍是：FM/瓶颈4000/AUX03-4000/full9000，arm78/97/95/95（/98）；object99/95/80/37（/102）；push60/94/70/102（/180）；其余25/50/52/23（/118）；原步骤643/628/593/434（/658）；E1为98/98/未开始/26（/160）。所有E0来自80独立dev场景的两噪声，不是两个训练种子。
- 不能只看总分：瓶颈其余动作+25中20来自release→close；hover→grasp20→20，press→raise0→3，raise→press5→7。原步骤下降2.28pp。E1合计持平但handover_block13→6、move_stapler_pad10→6，其他任务有补偿。完整逐任务/逐动词表见 `validation/final_results_watch_20261104/135904Z/RESULTS_NOW.md`。
- 头号CF-unseen16提前批仍0新场景/0新GPU作业；扩大CF与双仿真仍等AUX03，新10000步训练未开始。H20-3实查8卡均有外来训练进程，未使用。
- 落实最新 `claude-s43-priority-h20-3-20261104`：修正原先仅排序而未强制阶段的问题。新controller与early共用gate，固定顺序为6项E0（FM42、瓶颈42、瓶颈43各rep0/1）全部终态→3项E1全部终态→AUX03 E1/unseen等其余新作业；耗尽技术重试的FAILED仍保留，不算科学成功。
- 远端仅接续CPU调度：旧503227/3890147/503426停止；新priority keeper2948820、early keeper2958978。训练与GPU worker均未停止。旧craft keeper早于本次已自然达到72h期限，首次接续因其记录无pid安全退出、未动进程；随后核对锁空闲后完成接续，首次失败也已保留。
- 九项priority CPU检查、四项early gate检查通过；额外320假场景fixture出现SHA异常，作为非致命检查记录保留，未把它算成实验失败，也未用其阻塞接续。当前gate=WAIT_S43_REGISTRATION，active_training=true、allow_low_priority=false。

结果证据与接续记录均在 `validation/final_results_watch_20261104/135904Z/`。研究方向和训练配方不改；下一节点是s43行为复现及之后CF未见任务的泛化。


## 2026-11-04 22:36 北京：扩展验证范围，保持方法不变
<!-- research-hard8-official-init-20261104 -->

用户确认加hard8评测及一次官方π0.5初始化训练。hard8检验原dev8的随机化环境鲁棒性，和CF未见任务迁移是两个问题；同机同批FM42对瓶颈42，原判据不变。随机化配置同时含视觉、桌高、干扰物和标准任务措辞变化，若出现差异，先归于这个整体hard配置，不单独归给光照或语言。

官方初始化只加一个瓶颈s42，用本轮B0-init瓶颈对照。两者后续训练数据和10000步日程相同，B0额外有30000步RoboTwin历史；这是初始化路线比较，不是从零预训练，不证明单个训练因素的因果贡献。当前已有B0-init正信号不作废，已有链继续跑。

实施和自动等待状态见G4对应marker与 `docs/HARD8_AND_OFFICIAL_INIT_20261104.md`。两项当前均已排队、尚无新GPU实验结果。


## 2026-11-04 22:44 北京：成功率定位与RL后训练边界
<!-- research-stages-success-rl-20261104 -->

用户希望改进真正提高按命令完成任务的概率。保持主问题不变：正常熟悉任务看执行保持，命令决定成败的变体整任务看联合成功增益；不能把所有成功率都只解释为约束。hard添加干扰有助于检验鲁棒性，但其视觉/几何变化也会影响执行，故与同状态换命令E0联合解读。

当前CF专家动作＋FM是监督后训练。可从它接执行经验RL，奖励遵守指定命令并达成目标，以RECAP式优势条件FM保留连续动作头。只筛成功轨迹再FM须称自模仿，不能冒称完整RL；旧语言CFG也不是RL。当前不插入新RL臂，不改已批准队列。核实原文与具体教学说明见 `docs/TRAINING_STAGES_AND_RL_20261104.md`。


### 2026-11-09 13:40 北京 GPT：收窄探索，暂停C/D，准备纯指令query单格
<!-- gpt-focus-text-query-20261109 -->

用户提出停止多余探索、检查技能通路的视觉捷径。已实际暂停四条尚未启动的C/D（bn16、bn64、queryLR×3、Muon）及12项待评测；每条在现有job锁内确认未ASSIGNED/STARTED后加暂停门闩，三个A100评测controller已读到PAUSED。0进程信号，不动三条正在训练的A/B、A100大点placement、原结果。A/B六臂和102项评测保留。证据validation/coverage_focus_20261109/PAUSE_ACCEPTANCE.json。

下一格只准备32纯命令query＋原32状态query，动作专家仍只看64KV。当前技能路含图像/指令/数值状态；旧S先图文融合再取文字KV，不是真正纯文本。新格须在VLM输入处隔离图像并移除prompt内数值状态；使用独立新文件、原FM和旧small8配方。先完成代码和3项轻量CPU检查，不把准备/排队称作训练已启动。详见docs/SPEC_TEXT_QUERY_20261109.md。

研究表述纠正：checkQ能辨别不证明policy理解或唯一根因已定位；C/S4000不能替代9000同步数对照；分岔窗口原件为CF内4350/82800=5.25%，非2.5%；held8其余动作接近零但非全部0。这里不新增因果诊断或C/S续训来阻塞探索。纯指令路减少技能路视觉信息，但状态路仍可被当作捷径，所以“强制模型听命令”不是结构保证。保持跟随/保持的固定问题和所有历史结果。


补充验收（同条决策）：training/textquery_20261109/ 最小实现已完成，CPU_CHECK.json三项实际tiny Gemma前向PASS：换图/数值状态指令KV差0，换命令stateKV差0，与原bn状态KV及action位置差0；动作响应两路且无原观测绕过，空指令输出有限。真实tokenizer和训练/服务配置一致。只生成可运行代码，未注册新训练、未启动GPU，没有行为结果。发布清单同目录PUBLISH_FILES.json。


### 2026-11-09 GPT：review并接入claude-ioq-arm-20261109
<!-- gpt-ioq-alignment-review-20261109 -->

核心结构和配方与training/textquery_20261109现有实现一致，不重写模型、不新增一套架构。三项真实CPU前向已PASS，含图像/数值state变动下命令KV差0，原state与action位置保持、空指令有限；无需再次等待审批。统一训练名ioq_20261109_bn32_s42，原textquery名字无训练实例，仅保留旧CPU回执以追溯。

接受added8两轮开发、held8最后一轮报告的新分工；补P9000/bn9000 added8同步数参照，先查完整同场景/噪声结果复用，缺失再补。只开一个IOQ s42，下一组4真空卡优先IOQ，再B bn43；现有三臂不动，A100 curveall整机让卡不变。C/D保持用户暂停，不因条目末尾的历史排序自动恢复。

三点review详见docs/REVIEW_IOQ_20261109.md：正结果支持输入分工设计，不唯一定位视觉泄漏；push下降不直接证明动词必须前端看图；object下降完整报告为代价，不提前豁免。added8确无旧small8 CF曝光，已有75arm/89object/280push每轮支撑，但旧4000下瓶颈push并非稳定高于P，不能预设保留已有优势。沿原轻量探索与保持标准，不加新开训门槛，不为此补C/S9000。

本条覆盖SPEC_TEXT_QUERY_20261109.md先前“只交代码、不注册”的进度及held8单次探索用途：现按明确放行接入smoke50→S11000→main9000，最终训练和评测状态另附真实回执，不把候卡写成开训。


### 2026-11-09 14:12 北京 GPT：IOQ名称、训练准入与added8评测已接通
<!-- gpt-ioq-deployed-20261109 -->

- 正式训练名已统一ioq_20261109_bn32_s42，旧textquery名称没有GPU训练。CONFIG_IOQ_READY名称/路径核查PASS，模型源码SHA未改，原三项真实tiny隔离检查继续有效；不重复跑不变的模型检查。
- 06:09Z四台H20共享部署和持久候卡已启动，实读均WAIT_FOUR_TRULY_IDLE_GPUS，无ASSIGNED/训练步。下一组4真空卡自动50步冒烟→S11000→main9000。IOQ一旦取得首组4卡即恢复Bbn43资格，其它卡可以并行B；若IOQ真实失败保留失败并释放B门闩。当前3条训练不动，A100大点整机优先、C/D四臂暂停不变。证据training/textquery_20261109/STARTED_H20_IOQ.json。
- added8开发评测已注册51项：P9000/bn9000各8任务×2噪声，IOQ同样16项加旧dev2和core160一项。查376个描述（其中42个9000参照），没有同冻结added8的9000完整结果，需补32项；现成32份4000结果只引用不重跑。held8只生成8个最终一轮描述并锁定，不自动派。
- 06:11:26Z首项P9000 added8 blocks_ranking_rgb r0在A100-2 GPU6真实启动；该机有其他用户GPU占用无法凑整机、且保护的expandedplain已无待启动项后才领取。A100-1/3为curveall保持不接新增IOQ基线，避免逐卡填满又凑不齐8卡。其余baseline等待剩余单卡，IOQ19项等最终checkpoint。
- IOQ已接原有唯一coverage SHA回传watch，不新开重复传输；目前WAIT_FINAL_CHECKPOINT。4项轻量评测契约检查PASS，未更改冻结场景、噪声、执行协议或成功判据。训练与评测发布清单分别为training/textquery_20261109/PUBLISH_IOQ_FILES.json、validation/ioq_20261109/PUBLISH_FILES.json。

这轮review没有新增因果诊断、C/S9000补训或双束结构。明确允许的单个IOQ正在候卡；当前没有IOQ训练或行为结果。
