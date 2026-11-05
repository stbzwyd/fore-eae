# RoboTwin 公开权重与本项目接口核查（2026-11-05）

> **SCOPE_CLOSED — 用户于2026-11-05收敛范围：只保留已下载的 π0 / 已有 π0.5 / 已下载 X-VLA。** 额外 StarVLA/Qwen 下载与 adapter 工作已取消；不启动其 GPU 评测。下文其他模型调查和原推荐仅留作历史记录，不是待执行计划。A100 supervisor 已停止；H20代理已精确停止其父子下载进程。文件及 partial 全保留，注册 `disabled=true`。

对应 `G4_PROGRESS` 决策 `claude-cleanup-m2-moda-20261105`。本次先读取模型卡、配置、上游适配器和本地环境；随后按已授权范围于 05:02Z 启动 A100 上的 StarVLA/Qwen 下载，H20 部署交给连接代理。没有环境安装或 GPU 作业。证据目录：`validation/public_ckpts_compat_20261105/`。

**归档的旧建议，已取消：接入 StarVLA/Qwen3-VL-OFT-RoboTwin2-All。** 它有公开的 50 任务权重、三相机接口和 14 维绝对关节输出，现有 StarVLA 环境已有对应 QwenOFT/Qwen3 实现。已有 X-VLA 也值得测，但它的 EE 输出、相机约定及 domain_id 必须按对应权重接入。已下载的 π0 是单任务模型，不能拿来代表 50 任务模型。

## 1. 我们实际使用的接口

| 项目 | 本地核实结果 |
|---|---|
| 仿真入口 | `eval/eae_run.py` → 历史 `run_native.load_runtime` → 本地 `benchmarks/RoboTwin2/scripts/eval_policy_xpolicylab.py` |
| 本体 | `demo_clean.yml` 的 `embodiment: [aloha-agilex]`；`env_cfg/aloha_agilex.yml` 的 `robot: aloha_agilex` |
| 原始相机 | `head_camera`、`left_camera`、`right_camera`，顺序为头、左腕、右腕 |
| 原始图像 | head/wrist 均 D435；相机表为 **320×240，fovy=37** |
| π0.5 输入映射 | `cam_high`、`cam_left_wrist`、`cam_right_wrist`；状态为原生 14 维，先归一化/编码再补到 32 维 |
| 执行动作 | 左臂 6 关节+夹爪、右臂 6 关节+夹爪，原生 14 维绝对关节目标；π0.5 反归一化后执行 |
| 既有步长 | π0.5 预测 50 帧，标准 E0/E1 按各自冻结协议执行；公开模型的原生 horizon 需单列 |
| 固定源码记录 | 既有 `official_eval_contract.json` 记录 `264b426e778b37ed390ca88f11bfdc4a025824df`；本次不改其内容 |

证据：`our_contract.json`、`LOCAL_CONTRACT.json`、本地 `eval/eae_run.py`、`benchmarks/RoboTwin2/env_cfg/task_config/{demo_clean,_camera_config}.yml`。三张图的输入尺寸可按模型原生预处理变为 224×224，但不能把只看头相机的模型称为“三相机同设置”。训练资产的相机外参仍须以模型实际训练版本为准；模型卡未提供时记为未确认。

**ctrl42 是本项目无反事实数据的任务微调对照，不是未微调的原始官方 π0.5。** 第 4 层表格应使用这个名称，避免把训练阶段混在一起。

## 2. 候选权重与可用范围

大小均为十进制 GB；下载体积不等于运行显存。固定版本与逐文件大小见 `CATALOG.json`。

| 权重 | 数据 / 任务范围 | 输入与动作 | 大小 / 状态 | 建议 |
|---|---|---|---|---|
| **StarVLA/Qwen3-VL-OFT-RoboTwin2-All** | 模型卡声明 50 任务，各 50 clean + 500 randomized 示范；发布第 140000 步 | head/left/right 三图→224；显式 `lang`；不使用本体状态；14D 绝对关节，50 帧 | 策略仓库 **9.785 GB**；现有构造器还需要 Qwen3-VL-4B-Instruct **8.887 GB**，未缓存时合计 **18.672 GB** | **新增首选**。同一仿真接口可适配；先载入和 1 场技术试跑，再 E0 / 第 4 层 |
| **RoboTwin 官方 cotrain/X_VLA**（已下载） | 官方命名为 RoboTwin cotrain；确切 clean/randomized 数量、各任务示范数未附随 archive 公布 | `ee6d`，模型 horizon30；左右手 xyz+rot6d+grip，各10维；语言条件；相机/domain 约定见下一节 | 压缩包 **3.208 GB**；主权重 **3.519 GB** | 已有资产可用，但不能直接送进 π0.5 的 14D joint 服务；先做独立 EE 适配 |
| **2toINF/X-VLA-RoboTwin2**（作者发布的另一份模型） | 作者仓库列 Agilex 双臂、每任务 50 示范；clean/randomized 具体组合未核实 | 作者 client 用头/左腕/右腕、domain6、EE，明确接受指令；完整训练相机外参未公布 | 主权重约 **3.519 GB**，未下载 | 与官方 cotrain 不是同一模型身份，不能把其部署参数直接移给已有 cotrain |
| **RLinf-Pi0-RoboTwin-SFT-adjust_bottle**（已下载） | **仅 adjust_bottle / demo_clean**；训练示范数量此处未确认 | RLinf/OpenPI 的 ALOHA 接口；PyTorch safetensors；须接其归一化和动作约定 | **8.068 GB** | 可做 adjust_bottle 独立实验；不能作为 dev8/50 任务联合模型 |
| **RLinf-OpenVLAOFT-RoboTwin-SFT-handover_block** 等 | 公开的是按任务命名的 SFT 模型；不是已找到的统一 50 任务模型 | RLinf 配方为 ALOHA、14D 动作/状态、chunk25；所查 HF config 保留大量原预训练 norm_stats，不能直接据此选 RoboTwin 归一化键；精确相机数/顺序未确认 | handover_block 仓库 **15.153 GB** | 单任务诊断备选。需 RLinf/OpenVLA-OFT 环境与专用适配，**先报告，不立即安装** |
| **zaleni/RDT2-RoboTwin-Full** | 社区卡声明 RoboTwin 多任务、全参 30000 步；未列任务数、clean/randomized、示范数 | 配置14D action/state，24帧；Qwen2.5-VL + FM；相机数/顺序和语言的具体训练接口未核实 | **17.576 GB** | 确有多任务发布，不能说“没有 RDT 权重”；但目前证据不足以放入同本体/同相机主比较 |
| **RDT-1B RoboTwin** | 搜到 OPT12 的 place_empty_cup、click_bell 单任务社区模型；官方集成指南本身不等于公开多任务权重 | 官方 RDT 需 T5、SigLIP、RDT 三类资源；这些社区模型的完整训练/输入契约未查齐 | 本次未下载 | 暂不作为跨模型主结果；没有找到合格权重不等于全网不存在 |

来源：[StarVLA 模型卡](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All)、[StarVLA 配置](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All/blob/9fae49581755f57944ec57f6787d214c0c0143f5/config.yaml)、[X-VLA 作者](https://github.com/2toinf/X-VLA)、[RLinf RoboTwin 文档](https://github.com/RLinf/RLinf/blob/main/docs/source-zh/rst_source/examples/embodied/robotwin.rst)、[OpenVLA-OFT 实际配方](https://github.com/RLinf/RLinf/blob/main/tests/e2e_tests/embodied/robotwin_grpo_openvlaoft.yaml)、[RDT2 社区发布](https://huggingface.co/zaleni/RDT2-RoboTwin-Full)、[RDT 官方集成](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/RDT_1B/README.md)。

StarVLA 的 `RGB observations only` 表示不输入本体状态，不能理解成“不输入语言”。实际 `_convert_obs` 传 `lang`，本地 `QwenOFT.predict_action` 将它送入 VLM。其卡片里 `no pretraining` 也不能理解成 Qwen3-VL 从零训练；这里仍有预训练 VLM。这份模型用的数据量不同于自有 FM，因此只用来测“其他 VLA 是否也忽视换指令”，不用于归因架构优劣。

## 3. X-VLA 的两个发布接口不能混用

已经下载的文件是官方数据仓库中的 `cotrain_ckpt/X_VLA/RoboTwin-cotrain-aloha_agilex-ee-0.tar.gz`，固定 revision `a967b852afa21a9cbf19a198f7e653109042e87c`。本地路径：

`/data/yandong.wang/ckpt/xvla_robotwin_cotrain/checkpoint/RoboTwin-cotrain-aloha_agilex-ee-0/ckpt-30000`

本地 config 明确：`action_mode=ee6d`、`num_actions=30`、`num_domains=30`、`use_proprio=true`。processor 为 224×224。archive 只有模型/配置/processor/tokenizer/state 等文件，没有 auto_map 所指向的 Python 模型实现，需使用对应 X-VLA 实现载入。

核对源码后发现：

- [作者 RoboTwin client](https://github.com/2toinf/X-VLA/blob/main/evaluation/robotwin-2.0/client.py)：发送 `image0=head`、`image1=left`、`image2=right`；`front_camera` 只是视频记录；`domain_id=6`。双手 proprio 为 xyz+rot6d+grip，实际20维；源码的14维注释不准确。最终转回 quaternion 并以 `action_type='ee'` 执行。
- [XPolicyLab X_VLA model.py](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/X_VLA/model.py)：`encode_obs` 当前只构建 **head 一张图**；[deploy.yml](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/X_VLA/deploy.yml) 默认 `domain_id=0`。它的 [meta.json](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/X_VLA/xvla/meta.json) 模板也只列 `vision/cam_head/colors`，且写的是 RoboDojo 数据占位路径，不能当作这份 archive 的训练清单。
- 作者 HF 模型卡存在 BridgeData/WidowX 模板残留；判断 RoboTwin 约定采用作者实际 client、README 和模型配置，不能从模板示例推断本体。

**结论：同为 X-VLA 不足以证明 cotrain archive 就是作者三相机/domain6 模型。** 先按已有权重配套适配器完成技术试跑，报告它实际使用的视角；如果论文主表要求三相机一致，需进一步确认权重训练契约或换用已明确三相机的发布，不能通过随手填三图“补齐”。30帧模型也不能复制末尾动作凑成50帧。

## 4. 官方 cotrain 仓库确实还有哪些模型

以下来自 [RoboTwin 官方数据仓库固定 revision](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/a967b852afa21a9cbf19a198f7e653109042e87c/cotrain_ckpt) 的实际文件列表，不是仅凭 XPolicyLab 支持列表推断。完整名字及字节数见 `cotrain_tree.json`。

| 目录 | 压缩包 GB | 文件名中的动作空间 |
|---|---:|---|
| AHA_WAM | 11.752 | 文件名未明示 |
| Abot_M0 | 8.020 | aloha_agilex / joint |
| EventVLA | 7.856 | 文件名未明示 |
| FastWAM | 9.653 | aloha_agilex / joint |
| GalaxeaVLA | 12.061 | aloha_agilex / joint |
| Pi_05 | 12.443 | aloha_agilex / joint，已拥有 |
| Spatial_Forcing | 12.474 | 文件名未明示 |
| X_VLA | 3.208 | aloha_agilex / ee，已下载 |
| X_WAM | 31.151 | aloha_agilex / ee |
| Xiaomi_Robotics_0 | 8.175 | aloha_agilex / joint |
| starVLA | 7.846 | aloha_agilex / joint |

所有压缩包单个均小于50GB，但这**不自动满足**同相机、同任务数据、无需新环境三个条件。其余项尚未逐个核完 camera/training/runtime，列为候选，未批量下载。官方 `starVLA` archive **7.846GB** 与上面作者组织的 Qwen3-OFT **9.785GB** 也不是同一份文件，不混写数据配方。

## 5. 接入 E0 / 第 4 层时的最小改动

1. 新建模型服务/adapter，复用已冻结的场景、指令清单和判据；不改 `step_eval.py` / `eae_launch.py`。将 checkpoint、模型原生 horizon、执行 horizon、相机列表、action_type、归一化键写进结果元信息。
2. StarVLA 按保存的统计反归一化14D absolute action，不复用 π0.5 的 delta→absolute 转换；头/左腕/右腕顺序固定。X-VLA 走独立 EE 执行路径，不能把20D rot6d向量截成14D关节。
3. **显式空字符串必须传到 tokenizer。** XPolicyLab StarVLA 当前使用 `instruction or instructions` 且空值回填 `task_name`；X_VLA 的 `resolve_prompt` 也把空字符串视为缺失，回填默认任务。第4层适配必须区分字段缺失和刻意传入 `''`，保存实际进入模型的文本。否则“空指令成功率”测到的是正常任务指令。
4. 每个模型至少先做一个正常指令场景，确认输出维度、动作单位、左右手及服务返回字段；失败只记录技术问题，不把接口失配当作模型不听命令。
5. 第4层三条件复用同一批初始场景与随机噪声协议，报告正常/空/错指令的整任务完成数，并额外记录实际文本。错任务指令应排除等价指令；任务完成不变表示此测试中对指令不敏感，是“视觉先验主导”的证据，**不能单独证明训练集记忆或全局完全不读语言**。
6. E0 先做可支持任务的换手/换物体/动作；ctrl42、FM42、瓶颈保留本项目同机同批主比较。外部大规模公开模型另列，不把跨训练数据规模的差值归给结构。

## 6. 本地环境和下一步

A100 已有 `/data/yandong.wang/workspace/shared/envs/starvla-a100`：torch2.6.0+cu124、transformers4.57.0、numpy1.26.4、flash-attn2.7.4、timm1.0.29；本地 StarVLA 有 Qwen3-VL 和 QwenOFT 实现。这里只核查包元数据和代码，**尚未运行该公开权重**。

本地预设 `playground/Pretrained_models` 不存在。当前 Qwen3 构造器会先 `from_pretrained(base_vlm)` 再加载策略 state_dict，故若其他缓存没有 Qwen4B，需要一并准备其8.887GB资源。建议真实落盘目录为各集群 `/data/yandong.wang/ckpt/starvla_qwen3_oft_robotwin2_all/` 和 `/data/yandong.wang/ckpt/qwen3_vl_4b_instruct/`；不使用跨主机本地盘链接。H20 环境是否相同留给调度主进程核对。

目前没有为 OpenVLA-OFT/RDT/X-VLA 创建或改动环境。任何需要新建环境的候选先报告依赖方案；不覆盖正在使用的 OpenPI/StarVLA 环境。新增下载由主执行进程授权，独立目录 `transfers/starvla_public_20261105/` 已生成固定 manifest。A100 于05:02Z启动，启动PID4138310；H20委托现有连接代理单次部署启动，不占GPU、不新建SSH登录。合计18,672,442,236字节/集群；采用4路HTTP Range、完整文件SHA校验、锁与有限重试，保留原π0/X-VLA下载记录。权重完成状态看该目录的 `STATE.json`，不能将启动回执当作下载完成。

## 7. 证据文件

- `CATALOG.json`：候选、固定 revision、文件体积、兼容结论。
- `LOCAL_CONTRACT.json`：本地接口与已读取文件路径。
- `SOURCE_SHA256.json`：本次抓取文件与本地来源的摘要。
- `FETCHED_URLS*.json`、`SOURCE_INDEX.json`：URL、成功/未成功抓取记录。网页 404 不当作该模型不存在。
- `xpl_*`、`xvla_client.py`：本次读取的实际 adapter 快照；上游 main 可变，以本次文件 SHA256 为准。

所有“未确认”均指当前资料缺失；没有把它写成模型失败，也没有据此阻挡既有训练和评测。


## 8. 已准备的独立 QwenOFT 服务（未占 GPU）

`eval/public_models_20261105/serve_starvla_qwenoft.py` 复用现有 `PolicyServerWrapper`、`PolicyNormProcessor` 和 websocket 协议。`REGISTRATION.json` 是待调度注册，**没有将任务插到现有队列**。只支持 `infer`，可接冻结 `step_eval.py` 的普通采样与 `eae_run.py` 的 fixed 模式；不支持 check/score/BoN/foresight。

关键转换：

- 原生 StarVLA14维顺序是 `[左6,右6,左夹爪,右夹爪]`，EAE/RoboTwin 是 `[左6,左夹爪,右6,右夹爪]`。新 adapter 使用索引 `[0,1,2,3,4,5,12,6,7,8,9,10,11,13]` 转换，**14维相同不代表能直接执行**。
- 反归一化复用训练 pipeline，`unnorm_key=new_embodiment`；关节 min/max，夹爪按既有阈值0.49。不手写替代公式，不改 checkpoint/config。
- 图像按头、左腕、右腕缩放224；显式空字符串和错指令原样传入 `lang`，不附加状态。QwenOFT 自带的“预测后续动作”模板后缀保留，这不是任务指令回填。
- QwenOFT 是直接回归，无扩散噪声采样。为兼容旧 worker 的传输断言，返回收到的 `noise_sha256`，并同时写 `noise_used=false` 和“仅确认请求字节”的语义。不能把它解释为两个模型使用了相同扩散轨迹；噪声复测对确定性模型不产生额外策略采样。
- 4项CPU边界检查通过：动作重排、视角/空指令保留、噪声语义、非法接口拒绝。实际既有 `PolicyNormProcessor` 的CPU检查也通过：从保存的统计恢复min/max边界和0.49夹爪阈值，报告 `NORM_CPU_CHECK.json`。真实 checkpoint 严格加载、1场动作验证与 H20 环境等价检查仍待GPU空闲时做，结果状态保持 `PREPARED_NOT_GPU_VALIDATED`。

准备清单已完成；首次GPU检查排在主线小试验和已有模型第4层之后。`--mode plan` 不加载Torch模型、不启动服务、不占GPU。


## 用户后续指令：删除额外下载（2026-11-05）

额外的StarVLA/Qwen模型实体与下载残片已经从A100/H20删除，累计约20.0GB；上面的下载和兼容性记录作为历史保留，不表示这些权重仍在磁盘或计划评测。π0、π0.5、X-VLA保留。删除回执位于transfers/starvla_public_20261105/A100_DELETED_EXTRA_MODELS.json和H20_DELETED_EXTRA_MODELS.json。
