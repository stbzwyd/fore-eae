# A100本地P评测

用户2026-11-05要求：模型在哪个集群就绪，就利用该集群的空卡直接训练/评测，不为统一H20而等权重中转。既有每台主机时段、真空卡、无抢占规则保持。

本批P与瓶颈s42在A100-3使用冻结专家缓存、E0 odd80（rep0/1）、E1 screen2 160场、执行25步。P先做click_bell ep1单场技术冒烟，通过后启动完整三项；瓶颈对照并行。worker和原launcher文件不改，用新launch.py选择服务、固定专家worker和主机GPU锁。

旧FM已有A100结果，已撤回本批重复服务，标REUSED_EXISTING，旧输出及取消尝试保留。E0引用ainterp_20261031_e0_fm42_r0的odd子集；E1引用a100r2_20261030_e1_fm42_screen2。它们标注为不同执行批次参照，不冒充本批新测。瓶颈s42此前没有本机匹配结果，因此仍补这一个必要对照。

CPU supervisor：python3 eval/pilots_a100_20261105/controller.py --supervise

runtime/CURRENT.json记录各作业状态；runtime/jobs/<job>/attemptN保存新名字的技术重试、原生log与durable EXIT，最多3次。只有原生summary complete和exit0才COMPLETE，单场启动不等于冒烟通过。看板每5分钟读取这些状态。原始结果在E/eval/results/a100pilot_20261105_*。

每项保留换手、换物体、抓→推、其余动作逐动词、原步骤和整任务；P对瓶颈是同机主比较，旧FM是复用参照。结果待完整后追加总账，失败原件不删。

旧FM重复评测撤回后，释放的6/7号卡分别加入P的E0 rep0/rep1：GPU0,6与1,7分场景执行；P整任务GPU2，瓶颈对照GPU3/4/5。单场P检查后共8卡并行，噪声按scene/episode/step/call确定，不依赖shard号。
