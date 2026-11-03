# cmdchan matched H20 dev evaluation

This batch follows cmdchan METHOD_SPEC §6: FM42/5000, channel/3000 and
shared/3000 each receive E0 dev rep0/rep1, followed by screen2 E1 rep0.
E0 uses the frozen expert panel on the same eight tasks and odd episodes 1–19.
The baseline is freshly evaluated in this batch; old CRAFT baseline results are
not substituted. Replicate/noise and execute25 protocols are unchanged.

Only new adapters are installed. The mature CRAFT controller, durable runner,
fixed-panel worker, eae_launch and step_eval implementations are reused.
Channel uses the reviewed cmdchan server; shared and FM42 use the same native
OpenPI policy server. No training or frozen source is changed.

GPU0/3–7 are used only when idle and after acquiring both existing GPU lock sets.
The separate GPU0 diagnostic is complete; GPU1/2 keep existing CRAFT jobs.
The existing supervisor handles controller recovery and independent attempts.
The six E0 jobs finish before the three E1 jobs are admitted. All new results,
attempt logs, checkpoint receipts and actual temporary/cache writes are on
`/data/yandong_claude_xfer/fore_eae`; old namespace result names are new symlinks.

Start on H20-4 inside a100ns:
`/usr/bin/python3 -B controller.py --supervise`.
