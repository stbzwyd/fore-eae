# H20 physical shared storage routes (2026-11-03)

Shared root: `/data/yandong_claude_xfer/fore_eae`. The old namespace path
`/data/yandong.wang/workspace/...` is backed by each host's `/home/.../a100root`;
the name alone does not mean NFS.

`install_routes.py` creates links only for missing future output directories:
CRAFT control/AUX checkpoint parents and incoming staging keys; full9000,
control and AUX E0/E1 results (including the two configured retries) and attempt
logs; cmdchan validation. It preserves every existing path and does not restart
any process. The in-flight full9000 checkpoint/staging stays on its old location
for this transfer; its future evaluations write shared results.

For the approved cmdchan arms, use the independent wrapper, inside `a100ns.sh`:

```bash
P=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
W=/data/yandong_claude_xfer/fore_eae/transfers/h20_shared_routes_20261103/cmdchan_shared_launch.py
$P -B "$W" --arm channel --mode plan
# Add the originally approved CUDA selection for smoke or formal train:
$P -B "$W" --arm channel --mode train --smoke-steps 20
$P -B "$W" --arm shared --mode train --smoke-steps 20 --fsdp-devices 4
```

Logs must also be redirected under shared `fore_eae/validation/cmdchan_20261103`,
not `/tmp`. The wrapper changes only `eae_config.RUN` (output root), sets shared
default data/cache arguments, and uses the untouched reviewed cmdchan launcher.
Formal checkpoint directories remain absent until training starts; precreating
experiment-directory links would trigger the native no-overwrite guard. Smoke
names are generated dynamically by `eae_config.smoke_config` and now go under
shared `validation/checkpoints` automatically. The real-FM identity smoke's
explicit output should be shared `validation/cmdchan_20261103/SMOKE_GPU_H20_20261103.json`.

Nothing here launches training. Old environments, source mirrors, initial
weights and completed results are read in place. Existing CRAFT receiver source
and its chunk/hash protocol are unchanged. Its legacy free-space precheck still
reads the old root; route deployment additionally checks the shared reserve.
