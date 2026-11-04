"""One later pi0.5-official-init bottleneck run; process-local recipe wrapper.

No existing launcher/queue is edited. The current expanded-data pair finishes
first. This comparison changes initialization history, not the architecture.
"""
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE = ROOT / 'training/scaleup_20261104'
CONTROL = ROOT.parent / '20261019_pi05_control_confirmation'
OFFICIAL_PARAMS = CONTROL / 'assets/pi05_base_official_jax/params'
NAMES = dict(s1='officialinit_20261104_bottleneck_s1_s42',
             main='officialinit_20261104_bottleneck_s42')
MANIFEST = SCALE / 'DATA_MANIFEST.json'
_SCALE = None


def import_scale(name='official_init_scale_recipe'):
    if str(SCALE) not in sys.path:
        sys.path.insert(0, str(SCALE))
    spec = importlib.util.spec_from_file_location(name, SCALE/'launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_launcher():
    global _SCALE
    if _SCALE is None:
        module = import_scale()
        native_configure = module.configure
        module.NAMES = {'bottleneck': dict(NAMES)}
        module.HERE = HERE  # Only this process: distinct query mean / metrics / experiment names.
        module.MANIFEST = MANIFEST

        def official_configure(arm, stage, *, fsdp_devices=8, checkpoint_root=None):
            if arm != 'bottleneck':
                raise ValueError('Only one official-init bottleneck arm is registered')
            cfg = native_configure(arm, stage, fsdp_devices=fsdp_devices,
                                   checkpoint_root=checkpoint_root)
            cp = Path(checkpoint_root or ROOT/'checkpoints')
            init = OFFICIAL_PARAMS if stage == 's1' else cp/'pi05_aloha_full_base'/NAMES['s1']/'1000/params'
            loader = dataclasses.replace(cfg.weight_loader, params_path=str(init),
                                         query_mean_path=str(HERE/'query_init_mean_official_pi05.npy'))
            return dataclasses.replace(cfg, weight_loader=loader)

        module.configure = official_configure
        _SCALE = module
    return _SCALE


def configure(stage, *, fsdp_devices=8, checkpoint_root=None):
    return scale_launcher().configure('bottleneck', stage, fsdp_devices=fsdp_devices,
                                      checkpoint_root=checkpoint_root)


def prerequisite():
    """Prevent this follow-up from jumping ahead of the existing expanded pair."""
    path = SCALE/'runtime/EVAL_READY.json'
    if not path.exists():
        return False, str(path)
    value = json.loads(path.read_text())
    return (value.get('status') == 'EVAL_READY'
            and set(value.get('completed_arms', [])) == {'plain', 'bottleneck'}
            and value.get('total_steps') == 10000), str(path)


def main():
    # Reuse the existing parser, dataset checks, pure-FM forwards, optimizer,
    # checkpoint scheduling and trainer. The external follow-up watcher owns GPU locks.
    tokens = sys.argv[1:]
    mode = tokens[tokens.index('--mode')+1] if '--mode' in tokens else 'inspect'
    if mode == 'train':
        ready, source = prerequisite()
        if not ready:
            raise RuntimeError('Official-init follow-up waits for both scale-up arms: '+source)
    if '--arm' not in tokens:
        sys.argv.extend(['--arm', 'bottleneck'])
    return scale_launcher().main()


if __name__ == '__main__':
    main()
