# Prepared recovery after workstation reverse bridge returns

Status: PREPARED ONLY. No network attempt, broker start, new SSH authentication,
public-entry change or GPU action was performed while preparing this directory.
The local preview confirms port22022 is not listening.

At2026-11-03 09:26:17.342849Z the control v2 generation lost its upstream SSH;
the legacy weight generation lost it at09:26:17.343256Z. Both transport logs say
`Connection to127.0.0.1 closed by remote host`, both have active=0, and ports
22022/22023/22024 disappeared. UPSTREAM_DISCONNECT.json preserves those records.
This simultaneous upstream failure is not attributed to the v2 implementation.

## Explicit activation by root after the user restores22022

Run with the system Python:

```sh
/usr/bin/python3 -B /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/transfers/ssh_pipe_pool_20261028/recovery_20261103_bridge_return/activate_after_bridge.py --execute
```

Without `--execute`, it only reads local configuration/kernel listener tables
and prints a preview. With it, an absent22022 returns WAIT_BRIDGE22022_NO_ATTEMPT.
No polling daemon or authentication-retry loop is installed.

Once the port exists, activation confirms both old lanes are failed/inactive,
checks the public entry is still the one captured during preparation, and
creates ATTEMPT.json exclusively before starting either lane. Re-running an
attempted generation cannot create a second authentication attempt.

- Control: copied passing v2_credit runtime, independent new state and socket.
- Weight: copied original v1 runtime, independent new state and socket.
- Each lane gets at most one BatchMode connection through the existing22022
  workstation route; password and keyboard-interactive authentication disabled.
- Both workstations warmups must succeed before the CLI entry is switched.
- H20 authenticated pools are untouched. Activation does not run a H20 command,
  bootstrap a H20 SSH connection, or require an OTP.
- Old failed pools/ledgers/results remain; no process is signalled.

The new public router keeps status/deploy/manual on control, explicit
weight_source/weight_destination and --ssh on weight. Explicit FORE_PIPE_CONFIG
retains priority. It uses the original basic client, so it does not forward the
unsupported optional timeout flag to the workstation CLI.

On success DEPLOYMENT.json records ACTIVE_DUAL_LANE, both PIDs and ssh_starts=1.
On failure it records FAILED_NO_RETRY with public_entry_switched explicitly set;
there is no retry or silent automatic fallback. Root can then use the existing
workstation/H20 pool state for the next recovery step.

Preparation artifacts: PREPARATION.json, LOCAL_PREVIEW.json, runtime code copies,
configs, router, activation script, and UPSTREAM_DISCONNECT.json. No state_* or
socket is created until explicit activation.
