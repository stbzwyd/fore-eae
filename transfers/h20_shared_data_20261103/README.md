# H20 shared dataset copy, 2026-11-03

The user requires H20 data to live on shared `/data`. The legacy `a100ns.sh`
mapped a local home mirror onto a path named `/data/yandong.wang/workspace`;
that namespace path was not shared storage.

Source on H20-3:
`/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/`.

Shared destination: `/data/yandong_claude_xfer/fore_eae/training/`.

Copied relative paths:
- `cf_demos/dev8_ep0_29_plus_motion_20261026/`
- `h20_public_base_20261026/lerobot/`
- `h20_public_base_20261026/hf_datasets_cache/`
- `h20_public_base_20261026/BASE_DATA_READY.json`

`raw_zip` is excluded by the explicit allowlist. No source is deleted or changed.
H20 has no rsync, so `copy_shared.py` creates final files atomically without
replacement, computes SHA during copying, verifies resumed partial prefixes, and
stops on conflicts. The operation is CPU/IO only. Script, logs, partial bytes,
heartbeats, inventory and completion receipts are all in
`/data/yandong_claude_xfer/fore_eae/transfers/h20_shared_data_20261103/`.

Checks: source/destination file count, logical file bytes, symlink/directory
counts, raw `du -sb` receipts, and the two CF hashes prescribed in G4_PROGRESS.
The old `BASE_DATA_READY.json` is preserved byte-for-byte as provenance; its old
absolute path strings are not the new launcher configuration. New launchers must
explicitly select the shared destination paths.
