# A100 多机复用：最小接入记录（2026-11-04）

当前不部署、不改队列。资源检查发现 A100-1/2 的16张卡均在运行 sipei.fang 的训练，没有空卡；不得启动采集或评测，不停止或干预这些进程。A100 三台机器的 `/data` 与现有环境可共享复用，无需迁移数据或权重。

## 当前代码不能直接多开

已只读核对 `training/scaleup_20261104/queue_data.py`、`collect_cf.py` 和 `training/craft_20261031/craft_queue.py`。

- `queue_data.py` 限定主机为 `deepx-a100-40g-3`，等待 AUX03 完成，再取得8卡锁。顺序是双仿真探针、CF采集、push准备/采集/验证、打包。这个排程保留。
- `collect_cf.py` 的 `fixed_batches()` 将固定清单分成每任务5场的chunk，`queue.Queue()` 只在一个进程内保证不重复。两台机器直接各执行全量采集，会同时领取相同场景。
- 场景输出固定为 `results_path/<task>/episodeNNN`。`result.json` 或 `execution_error.json` 已存在才算终态；没有终态不能判断另一机器是否正在写，不能只依靠这个存在性检查实现多机排重。
- `lane_paths()` 的可写缓存和日志只包含 `gpuN_laneM`，没有主机名。共享 `/data` 下，两台机器相同GPU编号会写入同一缓存路径。
- `craft_queue.acquire()` 使用 `validation/recovery_20261026/gpuN.lock`。此锁服务现有 A100-3 调度，若直接在 A100-1/2复用，会把不同机器的同号GPU当作同一资源。
- 当前 `COLLECTION_STATUS.json` 是一个收集进程的整体收据；多机不能各自把它写成“完成”。必须按全清单终态汇总。

## 有真实空卡后的最小接入

优先把空卡用于已经批准的扩大CF采集；不新增训练臂、不改800个固定场景、不补成功种子、不改专家实现与训练配方。

1. 新增 `collect_cf_multihost.py`，在进程内复用原 `collect_cf.task_run()` 和 `fixed_batches()`，不改原采集文件。任务键由清单SHA、task、episode列表确定，所有主机共享一个领取目录。
2. 每个chunk使用共享文件系统的 `flock(LOCK_EX|LOCK_NB)` 独占锁，拿锁后再次检查逐场终态；领取记录写 hostname、PID/start_ticks、GPU、episode列表、日志与开始时间。锁必须传给真正的仿真子进程，控制器重启时不能在旧worker仍写入时重新领取。心跳过期只报警，不能直接偷走仍被持有的锁。
3. A100-1/2 使用带hostname的GPU锁、运行目录和缓存目录。启动前核对本机实际GPU进程；只有真正空卡才使用。A100-3保留既有GPU锁协议，其数据控制器已经持有8卡锁时复用这些锁，避免嵌套重锁。
4. 仿真结果继续落到同一个固定 `results_path`，worker缓存/临时目录/日志加hostname。每机单独写收据；全局 `COLLECTION_STATUS.json` 仅在整个冻结清单全部达到终态时标记完成。技术错误和已有部分结果全部保留。
5. 新增 `queue_data_multihost.py` 包装旧数据队列，只在进程内把CF阶段命令替换成新领取入口，其他阶段原样复用。若届时原队列仍在等待，可只切换等待中的控制器入口；A100-3稍后也进入同一个claim池。**不能让A100-1/2使用claim而A100-3仍使用不识别claim的原collector。** 已在执行的worker不杀、不重复启动。
6. 首先每卡一个仿真进程。每卡两个进程继续采用既有双仿真探针选择，不因多机接入另设研究门槛。保留原数据链的有限环境重试，不能无限反复领取失败chunk。

## 评测分配的备选

如果不切换等待中的数据控制器，先分配独立的原dev8 hard评测或CF未见任务评测更直接。一个比较块必须把 FM 与瓶颈放在同一台机器、同一批冻结场景和同一噪声重复上；可以按任务块分给不同机器，但不能把FM放A100-1、瓶颈放A100-2直接算方法差值。主机/批次写进输出路径与报告，现有A100-3训练优先级不变。

本记录只保留后续接入依据。目前没有新增多机wrapper、没有改动活跃文件、没有启动GPU作业。

## 后续授权与实现（2026-11-04 15:03Z）

用户随后批准空卡自动补任务，现已新增 `training/scaleup_20261104/collect_cf_multihost.py` 和 `queue_data_multihost.py`。这条更新替代上文“未实现wrapper”的准备状态；之前16张卡被占用的实测记录仍保留，不能据本条推断现在有空卡。

CPU并发验证通过，收据在 `multihost_cpu_attempt1/CPU_CHECK.json`：4个独立进程领取40个模拟场景、没有重复；真实子进程继承claim、GPU和lane锁，父端关闭全部句柄后仍不能重复领取；跨控制器重启保留最多4次环境尝试；一个失败任务不取消其他任务。

公共A100节点在实测空卡时调用一次：

```bash
/usr/bin/python3 -u -B "$E/training/scaleup_20261104/collect_cf_multihost.py" \
  --gpus 0 --one-chunk --receipt "$UNIQUE_RECEIPT" --execute
```

`--max-chunks 1` 与 `--one-chunk` 等价。`--receipt` 使用每次独立的新路径；末行也打印相同的compact JSON。`status` 为 `SUCCESS`、`FAILED`、`NO_WORK` 或 `SKIPPED`，附 `claimed_chunks` 和 `global_complete`。没有空卡是 `SKIPPED`；全部场景完成或剩余chunk正被其他worker持有，是 `NO_WORK`。公共节点可据此退避，避免反复启动空任务。

实际GPU锁路径为：

- A100-1/2：`validation/a100_pool_20261104/locks/deepx-a100-40g-{1|2}/gpuN.lock`。
- A100-3：保留 `validation/recovery_20261026/gpuN.lock`，由原数据队列取得8张卡后传入 `CRAFT_LOCK_FDS`。普通公共节点不在A100-3抢先运行CF。

共享chunk池在 `eval/results/scale16_s2000000_20261104/multihost/`，其注册文件固定清单SHA与每chunk5场。领取锁跨主机共享；host/lane缓存和日志隔离。A100-3重试时还用lane锁避免与仍存活的旧worker共用GPU缓存。真实仿真仍是原 `collect_cf.py --worker-task ...`，专家、种子、场景输出和打包逻辑没有改动。

### 主数据控制器的切换

只在 `data_runtime/CURRENT.json` 仍为等待阶段、且没有活跃数据runner时切换。由主代理读取 `SUPERVISOR.json` 与 `CURRENT.json`，核对PID/start_ticks和命令行；先终止旧CPU supervisor，再终止它的等待controller。不要操作AUX03 trainer，也不要终止已开跑的采集worker。保留整个 `data_runtime`，随后用新日志运行：

```bash
nohup /usr/bin/python3 -u -B \
  "$E/training/scaleup_20261104/queue_data_multihost.py" --supervise \
  > "$UNIQUE_SUPERVISOR_LOG" 2>&1 < /dev/null &
```

新的supervisor重启自己的child时继续使用这个新入口；只有CF阶段换成共享领取器并等待其他主机的chunk。AUX03前置、双仿真探针、push链、打包以及训练优先级保持原样。不能保留旧无claim collector并同时启动远机预采集。

本实现任务未启动GPU或自行切换控制器，部署状态以主代理记录为准。
