# S：只分离、不压缩

`seponly_model.py`实现2×2中的S格。模型直接继承原`Pi0`的参数构造，相对P格新增参数为0，没有技能query、状态query或新投影层；B0加载器与P格相同。损失只用原FM，噪声、时间采样、图像增强和32维归约与P/C/bn42一致。

共同配置保留`ck_queries=4`作为现有步骤数据开关，所以P/S都有三个未调用的检查头参数叶。它们由原`CheckpointWeightLoader`的`ck_.*`补齐规则处理；“S新增参数0”指S和匹配P的参数树完全相同，不能写成连共同检查头也不存在。

一次训练或采样先生成两路KV：

1. 原图像和本体状态，任务文字为空。保留这一路全部有效KV。
2. 原图像、本体状态、实际任务文字。只向动作专家开放指令文字对应的KV。

指令边界由现有`training/loss_variants/language_condition_bridge.py`的`tokenize_with_instruction_span`提供，使用当前SentencePiece的真实字符/字节offset，并核对原token IDs。BOS、Task/State/Action模板、本体状态和padding不算指令；不按固定token数量截取。极少数横跨模板边界的token沿用该函数的排除规则。

两路K各自保留已经施加的RoPE。动作位置从两路有效前缀长度的较大值继续。动作注意力分别保留两路padding mask，不重新给拼接后的KV编号。静态JIT缓存保留一段文本长度的槽位，其中非指令槽位清零并屏蔽；这些padding槽位不构成额外可读信息。没有对真实指令token做压缩。

接入接口：

- 模型配置：`SeparationOnlyConfig(**dataclasses.asdict(native_cfg.model))`。
- 数据配置：`SeparationDataFactory(native_cfg.data)`。上游已带`CraftDataFactory`，这里不重复添加状态transform。
- 训练/服务均先安装原CRAFT observation adapter，再调用本文件的`install_observation_adapter()`。
- `sample_actions`及`sample_and_check`使用同一分离缓存。检查头无训练目标，`select=first`的score返回接口占位0。

CPU检查入口：`check_s_cpu.py`。结果在`S_CPU_CHECK.json`，通过后`S_READY.json`仅表示可进入已授权的GPU冒烟；GPU速度和50步稳定性要以实际冒烟记录为准。
