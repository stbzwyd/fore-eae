# R1 无 CF 对照

两臂都由 B0 开始，50 步独立冒烟 → S1 1000 → 新优化器 main 9000，batch 64、seed 42、纯 FM。plain 使用原读取接口，bn 使用原 32+32 query；不改模型数学。与 small8 s43 的四段配置逐字段比较见 CPU_CONFIG_ACCEPTANCE.json；seed 43→42 是用户明确指定的差异。

只关闭 CF 数据源：不传 --cf-demos，清空 EAE_CF_*，基础 LeRobot/字幕/归一化沿用 small8 的基础部分。create_torch_dataset 若构造 MixtureDataset 立即报错。每个原始样本检查 CF 来源标记，每个实际交给 trainer 的 batch 计数；前 200 批的 CF_SAMPLE_AUDIT.json 必须为 0。采样预取不计入实际消费数，诊断标记在进模型之前移除。

H20-2 上 plain 固定 GPU0–3，bn 固定 GPU4–7；主机 GPU 锁后复查 NVML 与显存，不抢占。所有锁由 durable runner 继承。代码与 runtime 在本目录，权重在 H20 物理共享 h20_shared_20261104/checkpoints 下。

完成后将 EVAL_READY 写入本目录和 coverage/runtime/eval_requests，复用唯一中转到 A100 的链路。评测由独立闭环队列处理；不因注册回执声称评测已开始。

启动：`python3 training/nocf_20261110/start_workers.py --host h20-2 --slots 2`。现有 supervisor 存活时返回 EXISTING，不重复启动。
