# Core main_rest independent confirmation

Authorization: `claude-core-mainrest480-confirm-20261112` in G4. No training.

Five frozen checkpoints (B0, expanded plain/bn, small P9000/bn9000), eight core tasks, episodes 40–99 from the already frozen `scene_manifest_20261029_100pt` main_rest panel. There are 480 scenes per model and 2,400 model-scenes total. Original core160 episodes 20–39 are retained and never overwritten.

The original core EAE worker and launcher are reused. Execute 25, denoise defaults, original scene text, scene/noise contract and task-dependent limits remain unchanged. Task limits are inherited from the original task code (ranking 1200, handover 800, other six 400), not forced to 400. The routing matches closed_loop: B0 uses the effective base variant; the other models use the existing coverage wrapper with 32 queries and their registered raw-prefix or bottleneck interface. The coverage wrapper only calls the existing scale server and explicitly sets its existing 32-query defaults.

Execution-only changes are new names, outputs, main_rest episode selection and single-task GPU sharding. All five models of a task share one A100 host. Model checkpoints and protocol remain fixed. Shared lease locks and live NVML checks protect occupied GPUs.

Run `register.py`, `check_cpu.py`, then `start_node.py` on each of A100-1/2/3 after the parent policy includes the 40 manifest job names. The first B0 hammer scene (episode40) is the real technical smoke and is retained in the full panel. Once it completes with the proper seed/text, effective base variant and execute25 command intervals, the remaining jobs start automatically. A failed smoke blocks additional jobs and leaves its report; no extra human approval is needed for a passed smoke.

The finite supervisor retries controller/environment failures using the existing durable job ownership and global attempt policy. Reports update every three minutes on A100-3 and at final completion. `REPORT.json`/`REPORT.md` distinguish partial and complete results; `FINAL_REPORT_READY.json` marks completion or exhausted technical failures. At terminal state, a frozen `FINAL_REPORT_SNAPSHOT.json` supplies five model rows to the existing append-only results ledger; `LEDGER_FINAL_RECEIPT.json` prevents duplicate terminal events. No result is zero-filled, hidden or selected by effect direction.

Two main comparisons are reported independently. Their combined bootstrap samples each `(task, episode)` once per draw and carries both model-pair differences together. Thus /960 means 960 paired observations on 480 unique scenes; with original core160, /1280 means 1280 paired observations on 640 unique scenes. Bell/clock are also reported separately. The original and new panels stay identifiable.
