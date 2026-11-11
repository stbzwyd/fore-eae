# Historical50 fixed scope and deadline

Authorized by `claude-experiment-freeze-20261111`. Exactly two models × 50 tasks × 20 existing scenes (100 registered jobs); no expansion. `SCOPE.json` freezes all job IDs and descriptor hashes without changing the original manifest.

Deadline: **2026-11-13 12:00 Beijing = 04:00 UTC**. The immutable UTC constant gates queue refresh, each claim, and the policy-launch entry, including restarts/direct launches. `CLOSED.json` remains a persistent no-resume marker. The independently running CPU watcher on each A100 writes a heartbeat every 10 seconds; near the cutoff it sleeps only until the deadline.

At cutoff each watcher marks unfinished jobs `STOPPED_BY_DEADLINE`, with `scientific_failure=false`; existing COMPLETE/FAILED records and all output files remain. It verifies owned durable runner and launcher identity (UID, start ticks, exact argv), captures all descendants, sends SIGTERM to each launcher, then gives the launcher's explicit cleanup handler up to 35 seconds. Any remaining descendant is stopped by its exact saved PID identity; no process-group signal is used. Other queues and other users are excluded.

The cutoff report reads results written no later than the deadline. Its headline contains only tasks where **both models completed all 20 frozen scenes**; single-sided and partially completed tasks remain in separate report rows. Missing results are not scored as failures. The report will be written to `CUTOFF_REPORT.json` at cutoff.

Four fake-clock CPU checks passed. Read-only live ownership checks passed on all three hosts. Installation changed only CPU observers/controllers; before/after GPU PID lists were identical. A100-1 dispatch was deliberately left paused for the separate nocf core160 priority operation; its deadline watcher is already active. Restarting its normal hist50 controller will load the new admission checks.

Entrypoints:
- Watcher: `python3 -B eval/scaleup50_reuse_20261110/deadline.py --watch` (one per host, flock protected).
- Idempotent watcher install: `python3 -B eval/scaleup50_reuse_20261110/install_deadline_cpu.py`.
- Add `--reload-controller` only on A100-2/3; A100-1 remains owned by the priority coordinator.
