# H20 CRAFT 4000 checkpoint 服务源代码兼容核验

2026-11-02 10:11 北京，结论：**PASS_CONFIG_SOURCE_PAIRING，无需修改正式 receiver**。

本检查只读，使用已认证的 `fore-remote h20-4 --purpose status` 共享管道，经 `a100ns.sh` 进入现有命名空间。没有新 SSH 认证、修改 H20 文件、启动模型、加载权重或占用 GPU。

## 实际入口

正式 controller 的 job.service=`craft` 经 `launch_h204_r2.py` 选择 `serve_craft_isolated.py`；后者调用 `isolated_boot.run(craft=True)`，校验54项冻结 source SHA，并优先加载 `eval/craft_h20_20261101/openpi_snapshot/src`。FM 对照也用同一冻结 snapshot。

因此正式 CRAFT 服务不使用 H20 共享 `code/pi05/src` 中的旧 pi0/config。共享旧版确实没有 `ck_pc_sg_true`，但它自己的旧 pi0 初始化也不访问该字段。单卡诊断复制新 pi0 后配上旧 config 的故障，是另一入口的混用，不应据此覆写正式评测代码。

## 核验

- A100 正式训练的 pi0.py 与冻结服务 snapshot 逐文件 SHA 完全相同：`33d3820c0a6062e09fff1ca92b929ab990cf93c7eb4ef7db3a40d7881603dd53`。
- pi0_config.py 也完全相同：`f0959de30480b0322c5a118ea54b8c171410b72731bba71edb6981fd59f75174`。
- H20 实际执行 `isolated_boot.run(True)`，仅将最后的 socket 服务主函数替换成配置检查，实际 boot/import/config 适配路径没有替换。`Pi0` 与 `Pi0Config` 模块均来自冻结 snapshot。
- 实际 `CraftPi0Config` 拥有 `Pi0.__init__` 访问的全部配置属性，缺失列表为空；`ck_pc_sg_true=True`、`ck_pc_w=0`、`craft_fm_only=True`、动作 spec `[1,50,32]`、skill/state queries 各32。
- 69项初始部署包清单中只有允许动态增加 baseline/jobs 的 `REGISTRY.json` 已变化，其余68项 SHA一致；冻结 snapshot 自身54项 SHA全通过。
- obj14 模型只改变辅助训练目标和等价内存计算，没有新增推理参数或改变参数树，已有 CRAFT 服务仍是对应推理架构。

## 4000 checkpoint 时会部署什么

`transfers/craft_objective_20261101/handoff.py` 复用原 transport 的 `source_manifest`。只枚举 `_CHECKPOINT_METADATA`、`params/**`、`assets/**`；不传 pi0.py/config，也不替换正式服务代码。分块SHA及完整校验后注册dev任务。没有“4000时再把新A100 pi0单文件覆写到H20旧环境”的路径。

## 边界和保留的失败

本检查没有恢复任何真实 CRAFT checkpoint，也没有证明未来 rollout 一定正常。它排除了已知的配置字段缺失路径；真正恢复、显存和行为仍由首次4000 dev作业验证。

两个初始审计脚本失败原件保留：attempt1错误地假设只在A100的PACKAGE_SHA也存在远端；attempt2错误地把已追加基线的REGISTRY视为静态源码。attempt3才按实际部署边界完成核验。这两次是审计脚本假设错误，不是正式服务故障。

证据：`H20_SOURCE_COMPATIBILITY.json`、`H20_ACTUAL_CONFIG_PROBE_attempt3.json`、`H20_STATIC_SOURCE_SNAPSHOT.json`。
