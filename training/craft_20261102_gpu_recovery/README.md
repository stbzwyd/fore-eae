# CRAFT obj14 direct eight-GPU recovery, 2026-11-02

Authorization: G4_PROGRESS marker `claude-craft-nan-decision-20261102`.
The failed `smoke20_obj1` remains unchanged. This recovery waives another single-GPU smoke and starts the authorized GPU FSDP path directly.

## Finite chain

`smoke50_gpu1` (8 GPUs, batch64, full objective, K16) -> S1 (1000) -> full (9000) -> bottleneck-only control (9000).
The already-authorized K8 fallback is allowed only for an OOM without a nonfinite-leaf record. Any nonfinite result stops the chain.
Experiment names remain `craft_20261101_obj14_*_s42`. Model, loss, data, initialization, LR and optimizer arithmetic remain the same. Old 41-source CPU acceptance is reverified; new guard has a separate acceptance record.

## What is checked

Each update checks every leaf of input parameters, input optimizer/EMA, gradients, optimizer updates, output optimizer, output parameters and output EMA. JAX reduces each leaf to a Boolean on device. Only those flags and scalar metrics are transferred to CPU. The first bad group/path/dtype/shape and step are written to `NONFINITE_LEAVES_STEP_n.json`, then the trainer stops. No NaN clipping, replacement, gradient skipping or silent update recovery.

`STEP.json` records completed finite updates and leaf coverage. A process merely existing is not a passed smoke. Technical failure creates an explicit `NEEDS_ATTENTION` line in G4_PROGRESS with the diagnostic source. The supervisor only recovers controller process/heartbeat failures (bounded retries), adopting an existing durable runner rather than duplicating training; it does not autonomously repair a numerical failure.

## Checkpoint evaluation

Events keep using `training/craft_20261101_objective_fix/runtime/eval_requests/`, which the active obj14 watcher already reads. Full4000/full9000/control9000 trigger SHA-verified transfer and the existing frozen H20 dev batch. The three completed FM baseline evaluations are retained. No new test evaluation is added.

Use `queue_gpu.py --supervise` only once after RECOVERY_ACCEPTANCE is PASS. Runtime and job directories are independent of the failed single-GPU attempt. Source files are pinned while running.
