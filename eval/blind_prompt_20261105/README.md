# 空指令 / 错指令对照（第4层）

这组实验测同一模型在原任务场景上对语言的依赖程度。任务、初始状态、相机、动作执行25步、显式采样噪声和原任务成功判据全部沿用 bnsdev E1。每个模型跑原指令、空任务文字、另一个任务的指令三种条件。

- 固定模型：无CF的ctrl42、FM42、纯FM瓶颈42/43。ctrl42是` s3B_ctrl_5k_g8/5000 `，不是未微调的官方预训练π0.5。
- 固定场景：dev8各episode20–29，80个场景，是bnsdev screen2前10个；每模型240场，共960场。
- 错指令：任务按dev8顺序循环映射到下一个任务，使用该任务episode20的官方任务文字，表在`MANIFEST.json`。
- 空指令只清空任务文字。π0.5中的离散本体状态仍由原transform写进`Task: , State: ...; Action:`，不能连状态一起清空。
- 原指令组先运行。首个chunk用同一显式noise，真实服务各接收一次native请求和wrapper原样请求，最大差≤1e-6才记通过。`CPU_CHECK.json`明确把这项标为尚未运行，不将CPU通过当GPU通过。
- 新`serve.py`在首请求跟踪真正的主前缀`TokenizePrompt`输入，验证显式`""`没有被默认任务文字回填、state存在；实际记录随job输出保存。
- 固定抽10个错指令场景ID录视频，四个模型使用同一10个ID，便于并排查看是否出现其他动作；不会全量录960段。

## 实现和启动

`worker.py`包装原`eae_run.main`，只在Websocket请求中修改`lang`。原`step_eval.py`、`eae_launch.py`、`eae_run.py`不改。新`launch.py`复用已验收的H20 native launcher、环境和FM/CRAFT服务，输出实体目录是`/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results/`。

`MANIFEST.json`、`REGISTRY.json`当前是冻结的协议与待绑定计划。现有H20 checkpoint实体路径/receipt就绪后，用包含四模型的JSON运行：

```sh
python3 -B eval/blind_prompt_20261105/bind_models.py --models <四模型绑定JSON>
```

它在共享`.../eval/blind_prompt_20261105/`生成独立的`MODELS_BOUND.json`和`REGISTRY_READY.json`，不覆盖最初计划。`prepare_bindings.py`可从已有bnsdev注册及ctrl42实体复制收据自动生成四模型绑定。然后在H20-4现有兼容namespace里启动CPU监督器：

```sh
python3 -B eval/blind_prompt_20261105/queue.py --supervise
```

队列在没有`REGISTRY_READY.json`时只等待，不占GPU。按最新恢复决策，只等瓶颈s43的E1完成，不再等待P/C/改法A/S训练或评测；空/错指令是单卡评测的第一优先，hard使用其他空卡。只用H20-4，确保每模型三条件同机同批。每次派工前检查新鲜的`H204_GANG_REQUEST.json`；有已就绪四卡训练请求就让出新派工机会，不杀已运行评测。遵守统一时段规则及现有GPU锁，取锁后再次核对进程和显存；最多并行4个单卡作业。环境错误最多重试3次，其它错误留档并让其他模型继续；原指令失败时其配对空/错指令标SKIPPED。

共享runtime的`READY_PENDING.json`每轮更新`utc/machine/ready/pending_jobs/available_slots/eligible_jobs/reason`。只有绑定和s43 gate都完成、没有四卡训练请求、确有满足原指令依赖的待运行作业时才为ready；没有绑定或可执行作业时pending_jobs为0，不阻塞其他调度器。

队列监督7天有限等待，CPU心跳20分钟无更新时重启CPU控制器；通过PID、启动ticks和job参数收养已启动runner，不杀GPU任务。实时状态、attempt和最终报告均写真实共享盘`.../eval/blind_prompt_20261105/runtime/`。

CPU检查：

```sh
/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python -B eval/blind_prompt_20261105/check_cpu.py
```

## 读结果

`report.py`逐场匹配后报告原/空/错成功数，空/原和错/原比值，并按任务拆分。基线成功数为0时比值记未定义。未完成或技术失败不记成失败场景0分。

预先列出的80%保留率和10pp下降作为该面板的语言依赖诊断阈值；它们不单独证明记忆或正确执行了错误指令。高空/错成功可以由场景先验支持，低错指令成功也可能包含分布外干扰。这里是诊断层，方法主指标仍是给定正确细粒度指令时的跟随及执行保持。


## 2026-11-05 首次实际启动后的导入修复

本目录的`queue.py`曾遮蔽Python标准库同名模块，导致Torch/HF在4个模型的original启动时失败，8个依赖条件跳过；没有有效rollout，不能计模型0分。新`_runtime_imports.py`在serve/worker/launch/check入口先加载真正的stdlib Queue/LifoQueue。H20真实Torch/HF/AutoProcessor导入已通过；原attempt0及全局失败状态保留在runtime/history，恢复后使用独立attempt1。取卡仍遵守原优先级与锁，不打断已有GPU任务。
