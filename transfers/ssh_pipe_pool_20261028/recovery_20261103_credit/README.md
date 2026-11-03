# Separate H20 control and checkpoint transports, 2026-11-03

## Active routing

At 2026-11-03 17:10:23 Beijing, the public entry
`/home/yandong.wang/.local/bin/fore-remote` was atomically switched to
`fore_remote_router.py` in this directory. Already-running callers retain
whichever socket they opened; none was signalled or restarted.

- status/deploy/manual/default calls: `config.credit.json`, v2_credit broker
  PID560548, `/tmp/fore-pipe-a100-1007-20261103-credit.sock`.
- Explicit weight_source/weight_destination: `config.previous.json`, legacy
  broker PID830539, `/tmp/fore-pipe-a100-1007-20261029-v3.sock`.
- `--ssh` retains the old route. An explicit `FORE_PIPE_CONFIG` always wins.
- The old client implementation and top-level config.json are unchanged.
  The router selects a config and calls that existing client, so it does not
  forward unsupported --timeout-seconds arguments to the workstation CLI.

The new broker is an independent exact copy of the 15-test-passing
candidate_backpressure_20261030 runtime. Its only new SSH bootstrap uses the
existing22022 workstation route with BatchMode, passwords and keyboard
interactive disabled, ConnectionAttempts=1. It succeeded on that sole attempt.
Workstation-to-H20 existing pools and every GPU process are unchanged.

## Why separate rather than switch bulk transfers too

The v1 outer protocol has known shared-reader backpressure. The credit-based
control generation removes that structure and also isolates control work from
bulk checkpoint traffic. This does not prove the user's transient timeout was
caused by that defect. Keeping weight traffic on the existing route avoids a
bulk-throughput change during the full9000 transfer. There is no automatic
bulk-path switch or new authentication/reconnect loop.

## Finite live checks

- First workstation request succeeded in2.91s including setup.
- A4MiB probe exceeded its20s deadline; retained in PROBE_4M_TIMEOUT.json.
- A1MiB in-memory upload with a deliberate2s non-reading consumer returned
  correct length and SHA in11.11s. Its concurrent short request returned in
  6.43s, before upload ended. This does not establish steady bulk throughput.
- The new optional timeout flag is unsupported by the workstation's older CLI.
  LIVE_ACCEPTANCE.json preserves that combined-check failure. No CLI flag is
  added by the installed router; EXISTING_CLI_H20.json documents the successful
  basic-CLI follow-up.
- ROUTER_ACCEPTANCE.json verifies the control broker, weight broker, explicit
  environment override, and H20-4 control response in2.61s. It passed before
  changing the public entry. No H20 login was created.

## Status and rollback

```sh
~/.local/bin/fore-remote --status
~/.local/bin/fore-remote --status --purpose weight_destination
```

The first inspects control; the second inspects the retained checkpoint route.
To restore only the old public entry, run this directory's `rollback_entry.py`
with `/usr/bin/python3 -B`. It checks that the entry still points to this router,
restores PREVIOUS_ENTRY.json's symlink, and signals no process. Both broker
ledgers, old transfer chunks and results remain preserved.

Current record: DEPLOYMENT.json. Runtime transport logs remain in runtime/;
code, configs and top-level receipts are sufficient for the Git handoff.
