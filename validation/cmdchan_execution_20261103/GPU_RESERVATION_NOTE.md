# H20-4 cmdchan GPU reservation

The existing CRAFT evaluation controller tests both `E/validation/gpuN.lock` and `E/validation/recovery_20261026/gpuN.lock` with nonblocking flock before admitting each new job. The independent `reserve_gpus.py` uses these exact paths inside `a100ns.sh`; no controller or training source is changed. Its lock receipts record device/inode for every held descriptor.

Approved reservation policy: reserve currently available cards 0–7 until shared4 smoke result is known (fallback capacity); once `SMOKES_PASSED.json` has `parallel=true`, release 1–3 and retain only 0/4–7. With 8-card fallback retain all8. Existing locks are never taken forcibly, and no process is signalled. On terminal COMPLETE/FAILED, release only when no tracked trainer/runner child is alive.

Deployment 2026-11-03 17:06 Beijing: helper PID3926120 saw queue FAILED and no live children, so wrote RELEASED and exited0. **No cards are currently held by this helper.** Identity failed max_abs_diff=0.0022005438804626465; root is investigating.

Shared source: `/data/yandong_claude_xfer/fore_eae/transfers/cmdchan_gpu_reservation_20261103/reserve_gpus.py`.
Shared state/logs: `/data/yandong_claude_xfer/fore_eae/validation/cmdchan_execution_20261103/gpu_reservation/`.

When the corrected queue is resumed, launch this helper after queue status is RUNNING or a tracked child exists, using `a100ns.sh /usr/bin/python3 -u -B <shared source>` in a detached process. The owner lock prevents duplicate holders. Do not launch while state remains FAILED with no child: it intentionally releases immediately.
