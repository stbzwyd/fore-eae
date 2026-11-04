# Bottleneck seed43 replica — 2026-11-04

Authorization: G4 markers `claude-bottleneck-s43-20261104` and the later
`claude-e1-h20-20261104` (H20 allowed wherever GPUs are free).

The recipe is the existing obj14 FM-only bottleneck: independent S1 from
B0/30000 for1000 steps, then its own S1/1000 parameters for a4000-step control.
The control retains the9000-step cosine schedule. Batch64, EMA.99, CF fraction.25,
32skill+32state queries and all frozen model/data/trainer code remain unchanged.
Both `TrainConfig.seed` and `CraftWeightLoader.seed` are43, so data order and
the B0-mean-plus-noise query initialization change together.

`RECIPE_DIFF.json` is a complete CPU dataclass comparison. The only recipe
differences from the actual s42 recipes are experiment names, the two seed
fields and the control's independent S1 path. H20 FSDP4 versus A100 FSDP8 is
reported separately as the authorized hardware difference. Global batch64
and the20-step smoke graph stay the same.

## Active H20 chain

Started2026-11-04T03:42:32Z on H20-4 physical GPUs3,4,6,7. GPUs0/1 became
occupied by new evaluations after the first idle check, so the queue used
the other four idle GPUs without interrupting any evaluation.

- Supervisor2974029; controller2974031; durable runner2974037; trainer2974040.
- Shared runtime:
  `/data/yandong_claude_xfer/fore_eae/training/bottleneck_s43_20261104/runtime_h20/`.
- Sequence:20-step S1 smoke → independent S1/1000 → control/4000 → dev request.
- At03:42:43Z the smoke had entered dataset initialization after loading norm
  stats; no optimization-step or smoke-PASS claim is made yet.
- The controller holds both existing H20 eval lock families under the local
  namespace's `validation/gpuN.lock` and `validation/recovery_20261026/gpuN.lock`.
  The descriptors are inherited by its durable runner and trainer.
- Checkpoints, receipts, dataset cache, compile cache, temporary files and logs
  are routed to the actual shared NFS root `/data/yandong_claude_xfer/fore_eae`.
  B0 and existing norm statistics are read from the unchanged local mirror.

H20 had no CRAFT training launcher installed. The deployment adds137KB of
frozen CRAFT dependencies, query mean and new wrappers, with a SHA manifest;
it copies no large dataset or checkpoint. The first controller import failed
because the original helper assumes a deeper path hierarchy. That startup
failed before any GPU trainer existed, was retained in `supervisor_boot.log`,
and was fixed using an unchanged helper copy in a deeper new directory.

The existing H20 `pi0.py` differs from A100 only in the dormant PCC
`ck_pc_sg_true` option. Here `ck_pc_w=0` and FM-only is enabled; the changed
PCC branch is not used. `H20_pi0_before.py` records that read-only comparison.
No H20 core file, running evaluation or A100 AUX03 was modified.

## Entry points

- `launch.py`, `check_config.py`: A100 recipe and CPU comparison.
- `h20_entry.py`: H20 shared-storage adapter over the frozen configuration.
- `h20_queue.py`: the active finite20→1000→4000 chain; do not start it again
  while its recorded supervisor is alive.
- `bottleneck_queue.py`: unused A100-after-AUX alternative. Do not start it
  while the H20 replica is running; both target the same experiment names.
- `STARTED_H20_gpu3467.json`, `STATUS_H20_LATEST.json`: deployment/readback.

The existing CPU proof and source SHA checks are reused; no new research
gate, loss, data split, or training arm was introduced. Behavioral conclusions
still require E0 dev rep0/rep1 and screen2 E1 with same-machine baselines.

## 04:25Z correction and technical retry

The initial smoke did **not** reach an optimizer step. It exited03:43:54Z
because CRAFT's training reference loader reads the CF demonstrations' source
`result.json` files to verify their private training seeds. Those small files
had not been deployed. The initial failed `jobs/smoke20/` remains untouched.

The repair enumerated all dependencies from the1627 CF segments:240 original
result JSONs totaling8,478,633 bytes, all with seeds200000–200038. All240 were
copied to shared `/data`, checked individually against A100 SHA256, and all1627
segments were read and verified on H20 by the same identity/seed rule. The
unchanged captions/index were copied locally from the H20 mirror into shared
`eval/step_annotations/clean50`; only the new H20 entry's path was changed so
the frozen loader can find the shared result JSONs. No recipe/data content or
model/data source changed. Evidence: `CF_PROVENANCE_DEPENDENCIES.json` and
`PROVENANCE_REPAIR_DEPLOYMENT.json`.

The supervisor now writes `STOPPED_NEEDS_ATTENTION` on a terminal failure
instead of leaving a stale `RUNNING` record. The retained failed attempt is
followed by a distinct `smoke20_retry_provenance_20261104` technical attempt,
with exactly the same20-step recipe. Restart receipt:
`STARTED_H20_provenance_retry.json` (supervisor54289, controller54644).

At04:25Z this repaired chain is **WAIT_GPU**, not training: all H20-4 GPUs are
busy, including GPUs3/4/6/7 with newly appearing GPU PIDs1210293–1210296 and
about16GB each. It will resume automatically when its four cards are free.
No occupying process was interrupted. S1 and control have not started yet.

## 04:58Z allocation correction

The fixed3/4/6/7 allocation was changed to **any four idle H20-4 GPUs** under
the existing "use whichever cards are free" authorization. Each allocation
pass takes one GPU snapshot, chooses four idle cards, and reserves the same
two existing lock families; global batch64 and FSDP4 remain unchanged.
`CURRENT.json` reports the free cards and actual selected cards.

Before deployment there was no live trainer and the old controller was in
WAIT_GPU. Only that waiting controller/supervisor (54644/54289) were stopped
by their recorded PID+start time, with their old states archived. The new
supervisor/controller are3454114/3454281. No evaluation or other process was
interrupted. At04:58:07Z all eight GPUs were occupied, so the actual status
remainsWAIT_GPU and no retry trainer has started. Evidence:
`BEFORE_ANY4_DEPLOY.json`, `STARTED_H20_any4.json`, `STATUS_H20_ANY4.json`.

## Automatic evaluation handoff (2026-11-04 04:29Z)

`register_eval.py --watch` is a CPU-only request consumer, PID978296 on
H20-4, started04:29:41Z. It currently reports `WAIT_CONTROL_COMPLETE`.
It waits for both the native control `TERMINAL.json` (COMPLETE, exit0,
step4000) and `eval_requests/control4000.json`; it does not admit a job just
because a checkpoint request exists.

After training finishes it appends nine new jobs to the existing CRAFT
registry under its registration lock: fresh FM42, control_s42/4000 and
control_s43/4000, each with E0 dev rep0/rep1 and screen2 E1. Batch ID:
`h20_bottleneck_s43_confirmation_20261104`. Unique groups `bns43_fm42`,
`bns43_control42`, `bns43_control43` preserve the original registry groups.
The frozen experts, dev odd episodes1..19, screen2 episodes20..39, noise
replicates and execute25 launcher are reused. Original jobs are unchanged.

The original controller/runner, idle-GPU checks, GPU locks and supervisor
perform all scheduling. If its prior finite batch has ended, the consumer
archives the old state and resumes that same supervisor, retaining every
completed job. No new scheduler or training arm is created. New result and
temporary paths, including retry1/retry2, resolve to the shared NFS root.

Runtime: `/data/yandong_claude_xfer/fore_eae/training/bottleneck_s43_20261104/eval_registration/`.
Evidence: `EVAL_REGISTRATION_CPU.json` and `EVAL_REGISTRATION_DEPLOYMENT.json`.
The CPU check verified no early/failed admission, the matched nine-job
configuration, unchanged original jobs, unique baseline groups and
idempotent append. Deployment readback confirmed the waiting PID was alive;
no GPU operation or registry mutation occurred at deployment.
