"""Finite CRAFT recipes; process-local adapters over the unchanged trainer."""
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
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'training/loss_variants'))
from craft_model_20261031 import add_craft_to_train_config, install_observation_adapter
from craft_data_20261031 import install_data_adapter

NAMES = dict(s1='craft_20261031_s1_fmonly_s42', full='craft_20261031_full_s42',
             control='craft_20261031_fmonly_s42')
B0 = ROOT.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'
CF = ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'


def configure(stage='full', *, smoke=0, aux_samples=16):
    name = NAMES[stage]
    steps = 1000 if stage == 's1' else 9000
    init = B0 if stage == 's1' or smoke else ROOT/'checkpoints/pi05_aloha_full_base'/NAMES['s1']/'1000/params'
    # Both smoke runs exercise the full auxiliary graph from B0, not just S1 FM.
    base_init = stage == 's1' or bool(smoke)
    _, cfg = eae_config.build_config(variant='check', exp_name=name, stage='B', steps=steps,
        fsdp_devices=1 if smoke == 20 else 8, init_params=str(init), seed=42,
        overrides=dict(ck_counterfactual_prompt=False, ck_pc_w=0.),
        schedule=dict(warmup_steps=200, peak_lr=2.5e-5, decay_steps=steps,
                      decay_lr=2.5e-5 if stage == 's1' else 1e-6))
    cfg = add_craft_to_train_config(cfg, base_init=base_init, craft_fm_only=stage != 'full' and not smoke,
                                    craft_aux_samples=aux_samples)
    return dataclasses.replace(cfg, batch_size=8 if smoke == 20 else 64, ema_decay=.99,
                               save_interval=4000, keep_period=1000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--stage', choices=list(NAMES), default='full')
    p.add_argument('--smoke', type=int, choices=[0, 20, 50], default=0)
    p.add_argument('--aux-samples', type=int, choices=[8, 16], default=16)
    a = p.parse_args()
    if socket.gethostname() != 'deepx-a100-40g-3' and a.mode == 'train':
        raise ValueError('Authorized training host is A100-3')
    if a.mode == 'train':
        proof = json.loads((HERE/'CPU_ACCEPTANCE.json').read_text())
        if proof['status'] != 'PASS' or len(proof['contracts']) != 8:
            raise ValueError('CPU contracts must pass')
        for name, digest in proof['source_sha256'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Re-run CPU contracts for changed source: '+name)
    cfg = configure(a.stage, smoke=a.smoke, aux_samples=a.aux_samples)
    original = eae_config.build_config
    def build(**kwargs):
        native, _ = original(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return native, cfg
    eae_config.build_config = build
    install_observation_adapter(); install_data_adapter()
    for key in list(os.environ):
        if key.startswith('EAE_CF_'): os.environ.pop(key)
    os.environ['EAE_STEPS_DIR'] = str(ROOT/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM'] = str(ROOT/'features/siglip_base_meanpool/lowdim.npz')
    args = ['--mode', a.mode, '--variant', 'check', '--stage', 'B', '--exp-name', cfg.exp_name,
            '--cf-demos', str(CF), '--cf-fraction', '.25']
    if a.smoke: args += ['--smoke-steps', str(a.smoke)]
    return eae_config.main(args)


if __name__ == '__main__': main()
