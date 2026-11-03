# full9000 recovery after the reverse channel returns

Current failure: `failed/obj14_full_9000.json`, 2026-11-03 09:29:18Z,
four existing-channel EOF failures. This is a transport failure, not a failed
checkpoint. The current watch reads `failed` only once at startup, so repairing
SSH or removing the marker alone does not restart this transfer.

Do not run recovery until the existing channel is restored and cmdchan smoke
has started. No new login or SSH master is created by the recovery entry.

On A100-3:

```bash
cd /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/transfers/craft_tuning_20261103
python3 -B resume_full9000.py inspect
python3 -B resume_full9000.py restart
```

`inspect` is local and read-only. `restart` first performs one read-only ping
through the existing route; an error aborts before touching processes or markers.
It verifies the existing CPU_ACCEPTANCE source hashes without changing either
handoff source. It signals only the recorded transfer supervisor/watch PIDs,
after checking their start ticks and command lines. Those processes are briefly
paused while checking for an active chunk put; if a put is running, they resume
and recovery aborts without changing the failure marker. Training and evaluation
processes are never signaled.

The original failure JSON is renamed, byte-for-byte, to
`recovery/obj14_full_9000_<attempt>/ORIGINAL_FAILED.json`; the receipt names it and
records its SHA. Previous STATE/SUPERVISOR are copied there, and old error files
and logs remain. A fresh, unchanged watcher reloads completed/failed sets. It
resumes the existing source manifest and remote staging directory. Every 256 MiB
block is checked by remote SHA; verified blocks are skipped, unmatched blocks
are retransmitted, and final full-file verification still runs before promotion.

The script is not an automatic retry loop. If its request fails, inspect the
saved states before running anything again. It will not restart a key already
recorded complete and will not remove a different key's failure.
