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
