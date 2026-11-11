# Historical50 runtime repair — 2026-11-11 01:57 UTC

The two first-task failures were technical startup failures, before any scene executed. The service accessed `repo_id` directly on `CraftDataFactory`, which stores the underlying data factory in `.base`.

The independent service now validates the same repository through that wrapper. The worker also binds the current job's `common50` before exposing the historical helper directory, preventing the old module with the same name from replacing the job identity. Policy failures now include the exit code and exact log path.

Both original attempt0 logs and FAILED receipts are retained; each first task received one explicitly authorized technical retry at attempt1. No original worker/scene/noise/physical-action loop was changed. Execute50, denoise10 and the historical B0 1000-scene contract remain unchanged.

## Actual execution

At 01:56:12 UTC, actual A100-1 reads confirmed:

| Model | GPU | First scene | Actions | Next scene |
|---|---:|---|---:|---|
| Expanded plain | 0 | Complete, success | 127 | episode1 |
| Expanded bottleneck | 2 | Complete, success | 125 | episode1 |

The first-scene technical gate accepts complete execution irrespective of task success. At 01:56:57 it had automatically released all remaining98 jobs. Four additional durable jobs had started: paired blocks_ranking_size on GPU3/5 and paired dump_bin_bigbin on GPU6/7. Thus six jobs were actually running and94 were pending. CURRENT's saved 2 RUNNING/98 PENDING was computed immediately before those four launches; the STARTED receipts record the actual new launches. No final 20-scene task result or 50-task aggregate is claimed.

## New R1 bottleneck priority

The verified R1 bottleneck now precedes other new work in this order: core160 → blank80(original/empty) → hard3 → held160. Its original checkpoint-verification gate remains active. A100-2 closure/coverage/IOQ CPU supervisors were reloaded; all15 GPU process IDs were unchanged and no GPU process received a signal.

## Validation and preservation

Three focused routing/protocol checks passed; the actual shared-environment expanded configuration also passed the repository-wrapper check. The native inference/action execution loop remains byte-identical to the historical worker. Three historical50 CPU supervisors were safely reloaded with existing GPU workers retained.

Selectivity's five models were already COMPLETE_CORE_PROXY_ONLY; they were neither modified nor restarted.
