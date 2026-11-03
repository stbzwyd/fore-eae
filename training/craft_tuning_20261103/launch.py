"""Approved control4000 -> AUX03 recipes; frozen model/trainer reused unchanged."""
import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'training/craft_20261102_gpu_recovery'
spec=importlib.util.spec_from_file_location('craft_aux03_frozen_launcher',BASE/'launch.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
NAMES=dict(previous.NAMES,aux03='craft_20261102_obj14_aux03_s42')


def verify():
    previous.verify()
    if 'claude-aux03-approved-20261103' not in (ROOT/'docs/G4_PROGRESS.md').read_text():
        raise RuntimeError('Missing recorded user authorization for AUX03')


def build_launcher():
    native=previous.build_launcher()
    frozen=native.configure
    native.NAMES=dict(NAMES)
    def configure(stage='aux03',*,smoke=0,aux_samples=16):
        if smoke:raise ValueError('Existing verified graph is reused; no extra smoke/recipe')
        if stage not in ('control','aux03'):raise ValueError('This continuation only launches control/AUX03')
        cfg=frozen('control' if stage=='control' else 'full',smoke=0,aux_samples=aux_samples)
        if stage=='control':
            # Preserve the original9000-step cosine schedule; only stop at4000.
            return dataclasses.replace(cfg,num_train_steps=4000,exp_name=NAMES[stage])
        return dataclasses.replace(cfg,exp_name=NAMES[stage],
            model=dataclasses.replace(cfg.model,craft_beta=.009,craft_gamma=.3))
    native.configure=configure
    return native


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['inspect','train'],default='inspect')
    p.add_argument('--stage',choices=['control','aux03'],required=True)
    p.add_argument('--aux-samples',type=int,choices=[8,16],default=16)
    args=p.parse_args()
    if args.mode=='train':verify()
    return build_launcher().main()


if __name__=='__main__':main()
