"""A100 push-only launcher using the unchanged EAE training recipe."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'training/motion_a100_20261027'


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--resume' in argv or any(x.startswith('--resume=') or x.startswith('--overwrite') for x in argv):
        raise ValueError('Only fresh initialization; resume/overwrite are prohibited')
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--mode', choices=('inspect', 'train'), default='inspect')
    p.add_argument('--exp-name', required=True)
    p.add_argument('--smoke-steps', type=int, default=0)
    p.add_argument('--cf-episodes')
    a, _ = p.parse_known_args(argv)
    if a.cf_episodes is not None:
        raise ValueError('Push experiment uses the unchanged all-frame CF sampler')
    plan = json.loads((HERE / 'plan.json').read_text())
    valid = [r['argv'][3:] for r in plan['recipes']]
    smoke = list(valid[1]); smoke[smoke.index('--exp-name') + 1] = plan['smoke_exp_name']
    smoke += ['--smoke-steps', '50']
    if argv not in valid + [smoke]:
        raise ValueError('Launcher arguments differ from the frozen push experiment')
    if socket.gethostname() != plan['expected_host']:
        raise ValueError('This launcher is authorized only for A100-3')
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ['EAE_STEPS_DIR'] = str(ROOT / 'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM'] = str(ROOT / 'features/siglip_base_meanpool/lowdim.npz')
    if not a.smoke_steps:
        os.environ.pop('EAE_SMOKE_AUDIT_DIR', None)
    if a.mode != 'train':
        os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
    import eae_config
    original_prepare = eae_config.prepare_imports

    def prepare():
        original_prepare()
        assert os.environ['HF_LEROBOT_HOME'] == plan['hf_lerobot_home']
        assert os.environ['HF_DATASETS_CACHE'] == plan['hf_datasets_cache']
        audit = os.environ.get('EAE_SMOKE_AUDIT_DIR')
        if a.smoke_steps:
            if not audit:
                raise ValueError('Smoke requires returned-batch observation')
            from motion_smoke_audit import install
            install(audit)

    eae_config.prepare_imports = prepare
    return eae_config.main(argv)


if __name__ == '__main__':
    main()
