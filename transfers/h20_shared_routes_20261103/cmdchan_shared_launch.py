"""H20-only storage wrapper; keep the reviewed cmdchan source and math unchanged.

Run inside ~/a100ns.sh with the existing OpenPI python. All new checkpoint,
smoke checkpoint, recipe receipt and dataset cache writes use shared /data.
"""
from pathlib import Path
import os
import sys

SOURCE = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')


def main():
    if not SHARED.exists() or not os.access(SHARED, os.W_OK):
        raise RuntimeError('Shared H20 output directory is not writable')
    sys.path.insert(0, str(SOURCE/'training'))
    sys.path.insert(0, str(SOURCE/'training/cmdchan_20261103'))
    import eae_config
    # CODE, POLICY, CONTROL, initial weights and feature constants were already
    # computed from the original source root. RUN affects only new output roots.
    eae_config.RUN = SHARED
    for path in ('launch_receipts', 'checkpoints', 'validation/checkpoints', 'cache/jax', 'tmp'):
        (SHARED/path).mkdir(parents=True, exist_ok=True)
    os.environ['JAX_COMPILATION_CACHE_DIR'] = str(SHARED/'cache/jax')
    os.environ['TMPDIR'] = str(SHARED/'tmp')
    defaults = {
        '--cf-demos': SHARED/'training/cf_demos/dev8_ep0_29_plus_motion_20261026',
        '--lerobot-home': SHARED/'training/h20_public_base_20261026/lerobot',
        '--dataset-cache': SHARED/'training/h20_public_base_20261026/hf_datasets_cache',
    }
    for flag, value in defaults.items():
        if not any(arg == flag or arg.startswith(flag+'=') for arg in sys.argv[1:]):
            sys.argv += [flag, str(value)]
    import cmdchan_launch
    # cmdchan uses ROOT for both reads and trace writes. Redirect only the
    # validation subtree via the installed link, not all ROOT/read paths.
    trace = SOURCE/'validation/cmdchan_20261103'
    if trace.resolve() != (SHARED/'validation/cmdchan_20261103').resolve():
        raise RuntimeError('Install the shared cmdchan validation route first')
    return cmdchan_launch.main()


if __name__ == '__main__':
    main()
