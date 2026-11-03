"""cmdchan arms on the FM42 recipe (plan.json argv), continued from FM42/5000 for 3000 steps.

--arm channel: frozen fp32 FM42 + zero-init command channel (only cmdchan/* trains).
--arm shared : same data plan, native full-network fine-tune (routing-vs-data control).
Both draw the same CF frame plan (cmdchan_data.py) at --cf-fraction .75.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FM42 = 'motiona100_20261027_v2_push_s42'
FM42_PARAMS = ROOT/'checkpoints/pi05_aloha_full_base'/FM42/'5000/params'
CF = ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'
# H20 mirrors carry the same pack under another name; identity is checked by content.
CF_SHA256 = {'segments.json': '48de59434c61ce577369afbe3c626789acc054e7b58b73541228b7b52dbb5a28',
             'state.npy': 'c8bae923b6cf6573cf2b9b9b89c0990a4fe7c4ed206d650ee006e2484007123a'}
STEPS = 3000
ARMS = {
    'channel': dict(name='cmdchan_20261103_channel_s42', fsdp=1,
                    schedule=dict(warmup_steps=100, peak_lr=1e-4, decay_steps=STEPS, decay_lr=1e-5)),
    'shared': dict(name='cmdchan_20261103_shared_s42', fsdp=8,
                   schedule=dict(warmup_steps=100, peak_lr=1e-5, decay_steps=STEPS, decay_lr=1e-6)),
}


def recipe(arm, exp, fsdp, smoke, cf):
    plan = json.loads((ROOT/'training/motion_a100_20261027/plan.json').read_text())
    a = list(next(r for r in plan['recipes'] if r['name'] == FM42)['argv'][3:])
    def put(flag, value):
        a[a.index(flag)+1] = str(value)
    put('--exp-name', exp); put('--steps', STEPS); put('--fsdp-devices', fsdp)
    put('--init-params', FM42_PARAMS); put('--cf-fraction', .75)
    if Path(a[a.index('--cf-demos')+1]) != CF:
        raise ValueError('FM42 CF pack changed')
    put('--cf-demos', cf)
    i = a.index('--schedule')
    while i < len(a) and a[i] == '--schedule':
        del a[i:i+2]
    for k, v in ARMS[arm]['schedule'].items():
        a[i:i] = ['--schedule', f'{k}={v}']; i += 2
    if smoke:
        a += ['--smoke-steps', str(smoke)]
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=tuple(ARMS), required=True)
    p.add_argument('--mode', choices=('plan', 'train'), default='plan')
    p.add_argument('--smoke-steps', type=int, choices=(0, 20), default=0)
    p.add_argument('--fsdp-devices', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--cf-demos', type=Path, default=CF, help='same pack, content-verified (H20 mirror name)')
    p.add_argument('--lerobot-home', type=Path, default=None, help='H20 base data root (as eae_data_variant.py)')
    p.add_argument('--dataset-cache', type=Path, default=None)
    a = p.parse_args()
    for name, digest in CF_SHA256.items():
        if hashlib.sha256((a.cf_demos/name).read_bytes()).hexdigest() != digest:
            p.error(f'{a.cf_demos}/{name} is not the FM42 CF pack')
    if (a.lerobot_home is None) != (a.dataset_cache is None):
        p.error('--lerobot-home and --dataset-cache go together')
    arm = ARMS[a.arm]
    exp = arm['name']+('_smoke' if a.smoke_steps else '')
    fsdp = a.fsdp_devices or arm['fsdp']
    args = recipe(a.arm, exp, fsdp, a.smoke_steps, a.cf_demos)
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/'training'))
    import eae_config
    if a.lerobot_home:
        original_prepare = eae_config.prepare_imports
        def prepare_new_root():
            original_prepare()
            os.environ['HF_LEROBOT_HOME'] = str(a.lerobot_home.resolve())
            os.environ['HF_DATASETS_CACHE'] = str(a.dataset_cache.resolve())
        eae_config.prepare_imports = prepare_new_root
    eae_config.prepare_imports()
    import numpy as np
    from cmdchan_data import frame_plan
    plan_stats = frame_plan(json.loads((a.cf_demos/'segments.json').read_text()), np.load(a.cf_demos/'state.npy'))[2]
    proof = dict(arm=a.arm, exp=exp, host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 actual_argv=args, batch_size=a.batch_size or 'recipe default', save_interval=1000, keep_period=1000,
                 init=str(FM42_PARAMS), cf_demos=str(a.cf_demos), lerobot_home=str(a.lerobot_home),
                 frame_plan=plan_stats,
                 trainable='cmdchan/* only, base fp32 frozen, no EMA' if a.arm == 'channel' else 'all (native recipe)',
                 source_sha256={x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                                for x in [Path(__file__), HERE/'cmdchan_model.py', HERE/'cmdchan_data.py']})
    if a.mode == 'plan':
        print(json.dumps(dict(status='PLAN', gpu=False, writes=False, **proof), indent=2)); return
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        p.error('Set CUDA_VISIBLE_DEVICES explicitly')
    for k in list(os.environ):
        if k.startswith('EAE_CF_'):
            os.environ.pop(k)
    os.environ['EAE_STEPS_DIR'] = str(ROOT/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM'] = str(ROOT/'features/siglip_base_meanpool/lowdim.npz')
    from cmdchan_data import install_data_adapter
    install_data_adapter()
    original = eae_config.build_config

    def build(*bargs, **kwargs):
        native, config = original(*bargs, **kwargs)
        config = dataclasses.replace(config, save_interval=1000, keep_period=1000,
                                     **({'batch_size': a.batch_size} if a.batch_size else {}))
        if a.arm == 'channel':
            from cmdchan_model import add_cmdchan_to_train_config, install_observation_adapter
            config = add_cmdchan_to_train_config(config, base_init=True)
            install_observation_adapter()
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = config
        return native, config
    eae_config.build_config = build
    trace = ROOT/'validation/cmdchan_20261103'/exp
    trace.mkdir(parents=True, exist_ok=True)
    (trace/'CMDCHAN_RECIPE.json').write_text(json.dumps(proof, indent=2)+'\n')
    return eae_config.main(args)


if __name__ == '__main__':
    main()
