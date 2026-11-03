# Approved cmdchan H20-4 execution

Run only on H20-4, inside `a100ns.sh`:

```bash
/usr/bin/python3 -B /data/yandong_claude_xfer/fore_eae/training/cmdchan_execution_20261103/queue.py --run
```

The local queue uses the unchanged five reviewed cmdchan files and the shared
output wrapper. It reuses the completed data-copy receipt, verifies five small
source SHA values, runs CPU plan, real FM42 identity, channel20 on GPU0, then
shared20 on GPU4-7. Only an actual shared4 OOM permits the approved 8-card
fallback. The one documented numerical identity discrepancy below may continue
as WARN; every other failure retains its record and stops.
After passing smoke checks it starts the fixed-name channel/shared formal arms
in parallel (GPU0 and GPU4-7), or sequentially when shared needs all 8 cards.

All logs, full-precision native metrics, process identities, exit records and
resource samples are under shared `validation/cmdchan_execution_20261103`.
`entry.py` only captures `wandb.log` metrics after native wandb initialization;
model, loss, RNG, optimizer and training-loop source are unchanged. This avoids
incorrectly reading a small nonzero delta as zero from four-decimal stdout.

The shared wrapper sets eae_config.RUN before config construction. Formal names
write to shared `checkpoints/pi05_aloha_full_base/cmdchan_20261103_{channel,shared}_s42`;
timestamped smoke checkpoint names write to shared `validation/checkpoints`.
The source model and FM42 initial parameters remain read-only in the old mirror.

The runner's final exit receipt survives an SSH disconnect or queue restart.
Rerunning the queue adopts existing running children and reuses passed stages;
failed records are not overwritten or automatically retrained. At channel1000
it writes `CHANNEL_1000_REVIEW.json` for the authorized review and does not change
LR/lambda autonomously. No GPU jobs run during preparation or source deployment.

`supervise.py` adopts the existing controller without restarting a live child.
It restarts an unexpectedly lost controller at most three times, and replaces
a controller whose heartbeat is stale for 20 minutes. Explicit FAILED or
COMPLETE states stop supervision; failed acceptance is never retried silently.
The scalar-metric wrapper removes its orchestration directory from sys.path so
the sibling queue.py cannot shadow Python's standard queue module.

## Recovery after the 2026-11-03 reverse-tunnel outage

Do not issue remote requests until the existing reverse channel has recovered.
From A100-3, first perform the read-only inspection and review its STATE,
NUMERIC_IDENTITY_DECISION and live queue/supervisor PID identities:

```bash
python3 -B /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cmdchan_execution_20261103/continue_numeric_identity.py --inspect
```

If the earlier deployment did not start a live queue, apply the prepared
continuation once:

```bash
python3 -B /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cmdchan_execution_20261103/continue_numeric_identity.py --apply
```

Apply uses a remote lock and repeats the live-process checks. It adopts an
already-running continuation without starting duplicates, and refuses to
restart any later smoke failure. The original identity FAILED state, supervisor
receipt and queue code are archived before replacement. Each command writes a
timestamped local receipt. A transport failure means remote delivery is unknown;
inspect again after channel recovery before attempting another apply.

The original exact-identity result remains FAIL. Three saved diagnostics showed
identical prefix KV and hidden states, exactly zero residual, a single-step base
velocity discrepancy of 7.15e-7, and exact rollout/check recovery when the extra
consumer was removed in a diagnostic. Real channel rollout differs by 0.00220
after ten steps. The user's standing instruction permits this engineering
discrepancy to be marked and the real 20-step smoke to proceed. No threshold is
changed, no PASS is invented, and none of the five core files is modified.
Continuation requires matching source and diagnostic SHA values and writes
ACCEPTANCE_NUMERIC_WARN.json. Plan and completed identity are reused; channel20,
shared20 and subsequent formal arms keep their original numerical/data checks.
