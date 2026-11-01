"""Independent CRAFT objective-fix recipe; no work starts without --mode train.

The original and memory-repair launchers stay immutable. CPU acceptance is
supplied separately after auditing the changed auxiliary objective.
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT / 'training/craft_20261031'
NAMES = dict(s1='craft_20261101_obj14_s1_s42',
             full='craft_20261101_obj14_full_s42',
             control='craft_20261101_obj14_fmonly_s42')
MODEL = HERE / 'craft_objective_model_20261101.py'


def plan():
    base = ROOT.parent / '20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'
    s1 = ROOT / 'checkpoints/pi05_aloha_full_base' / NAMES['s1'] / '1000/params'
    return dict(status='PREPARED_NOT_STARTED', names=NAMES,
        original_recipe=str(ORIGINAL/'launch.py'), seed=42,
        model='CraftObjectiveFixConfig', objective='FM unchanged; auxiliary executable14D and step-time masks',
        stages={s:dict(exp_name=NAMES[s],steps=1000 if s=='s1' else 9000,
            init_params=str(base if s=='s1' else s1), fm_only=s!='full',
            warmup_steps=200,peak_lr=2.5e-5,decay_lr=2.5e-5 if s=='s1' else 1e-6)
            for s in NAMES},
        smoke=dict(single_steps=20,single_batch=8,all_gpu_steps=50,all_gpu_batch=64),
        data=dict(cf_demos=str(ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'),
            cf_fraction=.25,steps_dir=str(ROOT/'eval/step_annotations/clean50'),
            lowdim=str(ROOT/'features/siglip_base_meanpool/lowdim.npz')),
        batch_size=64,ema_decay=.99,aux_samples=16,allowed_oom_fallback_aux_samples=8,
        checkpoint_requests=[dict(stage=s,step=n,experiment=NAMES[s])
            for s,n in [('full',4000),('full',9000),('control',9000)]])


def verify():
    proof = json.loads((HERE/'CPU_ACCEPTANCE.json').read_text())
    contracts = proof.get('contracts', [])
    if proof.get('status') != 'PASS' or len(contracts) != 8 or any(c.get('status') != 'PASS' for c in contracts):
        raise RuntimeError('New objective CPU acceptance is incomplete')
    sources = proof['source_sha256']
    required = [MODEL, HERE/'launch.py', HERE/'queue_objective.py', HERE/'train_runner.py',
        ROOT/'training/loss_variants/craft_scoring_repair_20261101.py']
    if any(str(p.relative_to(ROOT)) not in sources for p in required):
        raise RuntimeError('CPU proof does not pin every new objective/launcher dependency')
    for name,digest in sources.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('New objective acceptance source changed: '+name)


def build_launcher(single=False):
    if single:
        os.environ['JAX_PLATFORMS'] = 'cuda,cpu'
        os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'
    spec = importlib.util.spec_from_file_location('craft_obj14_native_launcher', ORIGINAL/'launch.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    sys.path.insert(0,str(HERE))
    from craft_objective_model_20261101 import CraftObjectiveFixConfig
    from craft_serial_grad_20261101 import install as install_serial
    original.HERE = HERE
    original.NAMES = dict(NAMES)
    native_configure = original.configure
    native_import_script = original.eae_config.import_script

    def configure(*args,**kwargs):
        cfg = native_configure(*args,**kwargs)
        return dataclasses.replace(cfg,model=CraftObjectiveFixConfig(**dataclasses.asdict(cfg.model)))

    def import_script(name):
        module = native_import_script(name)
        if name != 'train':
            return module
        if single:
            from craft_staged_train_20261101 import install as install_staged
            module = install_staged(module)
        else:
            module = install_serial(module)
        from craft_progress_20261101 import install as install_progress
        return install_progress(module)

    original.configure = configure
    original.eae_config.import_script = import_script
    return original


def main():
    if '--plan' in sys.argv:
        print(json.dumps(plan(),indent=2))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['inspect','train'], default='inspect')
    parser.add_argument('--stage', choices=list(NAMES), default='full')
    parser.add_argument('--smoke', type=int, choices=[0,20,50], default=0)
    parser.add_argument('--aux-samples', type=int, choices=[8,16], default=16)
    args = parser.parse_args()
    if args.mode == 'train':
        verify()
    return build_launcher(single=args.smoke==20).main()


if __name__ == '__main__':
    main()
