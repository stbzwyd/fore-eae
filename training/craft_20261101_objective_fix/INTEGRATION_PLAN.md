# CRAFT objective 修复：待接入的独立执行入口

本文件与三个入口只做准备。没有启动进程、没有修改旧队列/旧 CPU proof/中转/调度规则。
最终接入由 root 进行。模型和新目标 CPU 检查另由模型审查负责。

## 修复边界

- 模型：`CraftObjectiveFixConfig` 继承原 `CraftMemoryConfig`，辅助目标只算执行的14维和各自步骤内时间掩码；原 FM 项保持原定义。
- recipe 由原 `training/craft_20261031/launch.py` 的 configure 构建，再替换模型类和独立实验名。没有手动重写数据、学习率和步数逻辑。
- S1 1000 步；完整方法和 FM-only 对照分别从同一 S1 的1000步参数开始，各9000步。
- 全局 batch64、seed42、EMA .99、CF比例 .25、原 CF数据目录、warmup200/peak_lr2.5e-5、完整阶段最终1e-6均保持原设置。
- 单卡全目标20步使用 batch8 和主存 Adam/EMA；8卡全目标50步与正式训练使用 GPU FSDP。8卡 K16 OOM时仅按已批准规则回退K8，不改batch64。

## 独立名字

| 阶段 | 正式 experiment | runtime attempt |
|---|---|---|
| 单卡20步 | `smoke_craft_20261101_obj14_full_s42_<timestamp>` | `smoke20_obj1` |
| 8卡50步K16 | 同上，另一个timestamp | `smoke50_obj1` |
| 8卡50步K8回退 | 同上，另一个timestamp | `smoke50_k8_obj1` |
| S1 | `craft_20261101_obj14_s1_s42` | `s1_obj1` |
| 完整方法 | `craft_20261101_obj14_full_s42` | `full_obj1` |
| 只有瓶颈的对照 | `craft_20261101_obj14_fmonly_s42` | `control_obj1` |

runtime 为本目录下的新 `runtime/`。没有读取旧 smoke20_mem1 的通过状态作为新目标的GPU验收。
每个训练结束必须有 exit0、独立STEP有限值记录、正确的实际步数；最初TERMINAL另外保留。

## 接入顺序（尚未执行）

1. 模型审查完成新目标 CPU 合同。root 组织新的 `CPU_ACCEPTANCE.json`：8个合同都有明确证据，目标改变涉及的梯度/目标合同重测；未改合同可按SHA重新核验后引用旧证据。必须包括新模型、helper、launch、queue、runner以及所有实际依赖源码SHA。
2. 在CPU上构建新旧recipe逐项核对：除模型类型、exp_name、S1初始化路径外，训练数据/日程完全相同。静态`--plan`不是这项动态核验，也不是CPU模型合同通过。
3. root 复核旧队列当时的真实状态。若仍是WAIT_ALL_GPU且没有trainer，按PID+start_ticks停止旧supervisor和queue，记录移交；不要停GPU7评测。若旧队列已开始训练，不通过本准备脚本抢占。
4. 确保 A100 eval drain 仍启用；原owner `craft_20261031` 不在本准备工作中更改。新队列沿用同一GPU锁，且拒绝在旧queue/supervisor活着时运行。
5. 使用新 `queue_objective.py --supervise` 接入。自动单卡20→等8卡→50步→S1→full→control；任何CPU/GPU验收失败停下保留，不宣称通过。
6. 接入前同时完成下面的H20接续；仅生成eval_requests不等于中转已部署。

所有命令默认不启动训练：`python3 -B launch.py --plan`、`python3 -B queue_objective.py`只输出计划。

## H20接续：必须显式接线，不可遗漏

新队列输出位置：`training/craft_20261101_objective_fix/runtime/eval_requests/`：

| event | checkpoint | 新方法标识建议 |
|---|---|---|
| full_4000.json | checkpoints/pi05_aloha_full_base/craft_20261101_obj14_full_s42/4000 | obj14_full_4000 |
| full_9000.json | checkpoints/pi05_aloha_full_base/craft_20261101_obj14_full_s42/9000 | obj14_full_9000 |
| control_9000.json | checkpoints/pi05_aloha_full_base/craft_20261101_obj14_fmonly_s42/9000 | obj14_control_9000 |

旧 `transfers/craft_20261101/handoff.py` 把源outbox、EXPECTED和接收registry写死；它**不会自动看到新目录**。不能仅启动新训练后继续假定旧watcher能接手。

建议另建 `transfers/craft_objective_20261101/` wrapper，保持分块256MiB/SHA/150GiB空间预留/复用已认证SSH规则，改为读取上表新outbox。接收端使用独立的staging/manifests/received记录，三项key或方法标识带obj14前缀，避免和旧对象互认。registry可使用同一冻结评测协议，但必须保留独立方法名称和objective_revision字段。

H20 当前 `h20_craft_dev_20261101` 的 FM42 E0 rep0/rep1 与 E1 screen2 已完成。若沿用这一冻结batch和噪声协议，可保留现有FM对照记录；若另起batch，则按同机同批规则重新登记对应FM。不能无标注把旧数据拼成新batch。

每个新checkpoint：E0奇数dev场景 rep0/rep1，E1 screen2；test继续锁定。完整4000一保存就发出请求，不等9000。训练完成也不意味着行为结果完成。

新目标不改变参数树/推理函数，旧 `eval/craft_serve_20261031.py` 从结构上应可加载；接入前仍须用新模型CPU sample_actions与旧推理类往返核验，记录SHA。若发现不同，新增服务文件，不能编辑已有四个评测入口或正在运行的服务。

## 尚未完成的验收

- 新目标完整CPU验收及source proof：由模型审查/root完成。
- 动态新旧recipe比较：未在本准备任务中执行。
- 新20/50步GPU试跑：未启动。
- 新H20 watcher/receiver/registry部署：未执行；上文只是明确接入方案。
- 旧队列仍由原supervisor管理，本准备工作未接管。
