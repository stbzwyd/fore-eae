# CRAFT single-GPU NaN diagnostic (2026-11-02)

The original failed attempt is immutable. This diagnosis is parallel to the approved eight-GPU smoke and cannot gate its start.

## What the saved evidence actually establishes

- `param_norm` is calculated after Adam/apply_updates on the new kernel parameter subset. The prior step's norm is finite; step2 loss and gradient norm are finite, but post-update kernel norm is NaN.
- The old code did not inspect every parameter/optimizer leaf. Thus the record does not establish which leaf is nonfinite; a metric reduction anomaly is still possible. A finite Optax global norm normally cannot hide a NaN gradient, but it is not a substitute for the requested per-leaf check.
- The initialization log prints all model leaves as float32. The optimizer uses AdamW beta2=.95, epsilon=1e-8, gradient clipping1.0, and the unchanged warmup schedule. A generic float16 epsilon-underflow explanation is unsupported.
- The native process returned -11 after its Python FloatingPointError traceback. This is a subsequent SIGSEGV/native-runtime failure, not evidence about research validity and not a proven cause of the NaN.
- Neither full step1 optimizer state nor step2 gradients were saved. The original bad parameter path cannot be recovered from the old scalar log alone.

## CPU checks

Attempt1 of the new diagnostic exposed a fixture-only duplicated initial params/EMA buffer, so donated update was rejected before running. It is retained and is not the original failure. Attempt2 used separate EMA buffers and ran20 finite updates, including no-reference, all-zero step masks, and invalid examples. Its trailing `param_dtypes=[]` field inspected the already-donated initial tree and is not a coverage measurement. Attempt3 adds explicit nonempty leaf/element counts, update counters, and change from a retained NumPy copy of initial parameters.

`PROBE_CONTRACT.json` tests the real host probe's flattening with NNX parameter states and Optax moments:2 parameter leaves/8 elements,5 optimizer leaves; an injected NaN is identified exactly at `['kernel'].value`, flat index1. The production replay separately records leaf finiteness and original metrics, including metric-only failure classification.

## Full-model reproduction preparation

H20-3 has B0 weights and Python but lacks the current CF and base LeRobot datasets. A CPU export is reconstructing the first two batches with original seed42, batch8, shuffle=True and8 workers. Only these preprocessed batches are transferred; no large dataset fill is authorized or needed. Original failed batches were not saved, so matching recipe and worker RNG does not permit claiming a historical byte-hash match.

H20's pi0.py differs from A100 in an unrelated PCC stop-gradient switch. The deployment refused to overwrite it. The diagnostic loads an exact A100 copy `replica_pi0.py` under the normal module name only within this process; import readiness was verified. All shipped sources are SHA checked through the existing authenticated FORE pipe. The H20 deployment is preparation, not an already-completed reproduction.

The H20 job is limited to2 full3B updates using the original CPU optimizer path, on one checked-empty H20-3 GPU. It writes pre/post grad/params/mu/nu/EMA per-leaf finite/min/max statistics and first nonfinite indices, plus original metrics. It exits after2 updates, on first failure, or after a2-hour timeout; there is no retry, checkpoint promotion, or scientific evaluation. Extra synchronization may mask a lifetime/race bug, so a non-reproduction does not prove the old path safe.

## CPU coverage update

Attempt3 completed20/20: each step inspected32 parameter leaves (17,168 float32 elements),32 gradient leaves,66 optimizer leaves, and32 EMA leaves. All remained finite. Adam and schedule counters reached20; maximum parameter change from the retained initial NumPy copy was2.2813677787780762e-5. Original metrics were separately finite. This corrects the incomplete trailing dtype field in attempt2, not the original full3B failure.


## 2026-11-02 01:52Z update: captured batches and isolated attempt2

The CPU batch export completed. Two current, real, post-transform batches are retained with SHA256 receipts (87,173,790 bytes total). Their aggregate auxiliary-sample signatures do not match the saved historical scalar log. Inspection found unseeded `np.random.default_rng()` calls in the original data adapters (`code/pi05/src/openpi/training/data_loader.py` and `training/loss_variants/craft_data_20261031.py`). Consequently config seed42 and fixed loader order do not reconstruct those auxiliary samples exactly. This is explicitly a same-recipe diagnostic, not a bitwise replay of the historical failure. No production RNG code was changed.

The first H20 attempt failed before any update in model initialization: the existing H20 `pi0_config.py` lacked `ck_pc_sg_true`, even though the diagnostic overlaid the corresponding A100 `pi0.py`. All first-attempt terminal receipts remain unchanged. This was a source-deployment compatibility error, not a NaN reproduction.

A separately named `attempt2/` now contains a complete isolated A100 OpenPI Python source snapshot (68 files), including both `pi0.py` and `pi0_config.py`. Every file is SHA checked. Remote `--check-config` passed and confirmed that both modules resolve inside that snapshot, with original batch8, seed42, AdamW and warmup schedule. The second finite two-update job is being dispatched under independent terminal/output names; it does not overwrite the first attempt or the original H20 installation. No conclusion about the original full3B nonfinite update is available yet.


## Final H20 diagnostic outcome (2026-11-02 01:58Z)

Isolated attempt2 completed two full-model updates and exited0; the runner finished at01:58:07Z. Each update inspected56 parameter leaves containing3,353,572,115 float32 values,56 gradient leaves,114 optimizer leaves, and56 EMA leaves. Every recorded pre/post leaf and original metric remained finite; no Adam second-moment leaf had a negative minimum. Step2 loss was0.42270258, grad norm8.81041908, and post-update kernel norm1806.64453125. Detailed original per-leaf receipts are mirrored in `attempt2/H20_UPDATE_EVIDENCE.json`; the compact count/classification report is `attempt2/FINAL_LEAF_SUMMARY.json`.

The historical step2 failure was **not reproduced**. This neither proves a CPU optimizer root cause nor proves that old path repaired: the current captured batches differ because auxiliary sampling was unseeded, hardware is H20 rather than A100, and per-leaf host inspection adds synchronization. The old NaN remains an unresolved metric-level observation without saved bad-leaf evidence. The independent8-GPU acceptance path is the appropriate authorized training gate and is not contingent on this diagnostic.

The H20 attempt emitted a GEMM autotune candidate/reference mismatch warning and unused-donation warnings, but returned finite full-model updates; these warnings alone are not treated as causes. The original failed attempt and the new initialization-compatibility failure are both retained alongside this finite run.
