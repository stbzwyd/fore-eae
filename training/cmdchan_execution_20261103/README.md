# Approved cmdchan H20-4 execution

Run only on H20-4, inside `a100ns.sh`:

```bash
/usr/bin/python3 -B /data/yandong_claude_xfer/fore_eae/training/cmdchan_execution_20261103/queue.py --run
```

The local queue uses the unchanged five reviewed cmdchan files and the shared
output wrapper. It reuses the completed data-copy receipt, verifies five small
source SHA values, runs CPU plan, real FM42 identity, channel20 on GPU0, then
shared20 on GPU4-7. Only an actual shared4 OOM permits the approved 8-card
fallback. Other failures retain every record and stop; they are not bypassed.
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
