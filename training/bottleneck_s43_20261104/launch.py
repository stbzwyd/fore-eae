"""Independent seed43 replica of the frozen obj14 FM-only bottleneck recipe.

No training/model source is copied or modified. Smoke uses the same 8-GPU,
batch64, FM-only graph; it does not select the legacy single-GPU smoke path.
"""
import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location(
    'bottleneck43_frozen_recovery', ROOT/'training/craft_20261102_gpu_recovery/launch.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
NAMES = dict(s1='craft_20261104_obj14_s1_s43', control='craft_20261104_obj14_fmonly_s43')


def verify():
    previous.verify()
    if 'claude-bottleneck-s43-20261104' not in (ROOT/'docs/G4_PROGRESS.md').read_text():
        raise RuntimeError('Missing seed43 authorization')


def build_launcher(*, fsdp_devices=8):
    native = previous.build_launcher()
    frozen = native.configure
    native.NAMES = dict(NAMES)

    def configure(stage='control', *, smoke=0, aux_samples=16):
        if stage not in NAMES:
            raise ValueError('Only the authorized seed43 S1 and FM-only control')
        if aux_samples != 16:
            raise ValueError('Keep the seed42 recipe unchanged')
        # Passing smoke=0 is deliberate: native smoke20 changes batch, FSDP,
        # objective and initialization. eae_config separately truncates this
        # unchanged recipe to 20 steps and gives it a distinct validation name.
        cfg = frozen(stage, smoke=0, aux_samples=aux_samples)
        return dataclasses.replace(cfg, seed=43,
            weight_loader=dataclasses.replace(cfg.weight_loader, seed=43), fsdp_devices=fsdp_devices,
            num_train_steps=1000 if stage == 's1' else 4000, exp_name=NAMES[stage])

    native.configure = configure
    return native


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', action='store_true')
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--stage', choices=list(NAMES), default='control')
    p.add_argument('--smoke', type=int, choices=[0, 20], default=0)
    p.add_argument('--fsdp-devices', type=int, choices=[4, 8], default=8)
    p.add_argument('--aux-samples', type=int, choices=[16], default=16)
    args = p.parse_args()
    if args.plan:
        print((HERE/'PLAN.json').read_text())
        return
    if args.mode == 'train':
        verify()
    native = build_launcher(fsdp_devices=args.fsdp_devices)
    # The frozen launcher owns data adapters, trainer installation, provenance,
    # separate smoke checkpoint directory and the A100 host restriction.
    sys.argv = [str(HERE/'launch.py'), '--mode', args.mode, '--stage', args.stage,
                '--smoke', str(args.smoke), '--aux-samples', str(args.aux_samples)]
    return native.main()


if __name__ == '__main__':
    main()
