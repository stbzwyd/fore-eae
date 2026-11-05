"""Small-data M2 / weighted sampling pilots over the frozen bottleneck recipe."""
import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = {arm: {stage: f'small_20261105_{arm}_{stage}_s42' for stage in ['s1', 'main']}
         for arm in ['m2', 'weighted']}
_NATIVE = None


def native_launcher():
    global _NATIVE
    if _NATIVE is None:
        spec = importlib.util.spec_from_file_location('small_pilots_frozen_recovery',
            ROOT/'training/craft_20261102_gpu_recovery/launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE = module.build_launcher()
    return _NATIVE


def configure(arm, stage, *, fsdp_devices=8):
    native = native_launcher()
    native.NAMES = dict(s1=NAMES[arm]['s1'], control=NAMES[arm]['main'])
    cfg = native.configure('s1' if stage == 's1' else 'control', smoke=0, aux_samples=16)
    if arm == 'm2':
        from pilot_model import CompressionOnlyConfig
        cfg = dataclasses.replace(cfg, model=CompressionOnlyConfig(**dataclasses.asdict(cfg.model)))
    # Truncate the original9000-step cosine schedule at4000, exactly as the
    # existing pure-FM bottleneck control. Do not retune LR for either pilot.
    return dataclasses.replace(cfg, seed=42, fsdp_devices=fsdp_devices, batch_size=64,
        exp_name=NAMES[arm][stage], num_train_steps=1000 if stage == 's1' else 4000,
        weight_loader=dataclasses.replace(cfg.weight_loader, seed=42,
            query_mean_path=str(HERE/'query_init_mean.npy')), resume=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=list(NAMES), required=True)
    p.add_argument('--stage', choices=['s1', 'main'], default='s1')
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--smoke-steps', type=int, choices=[0, 50], default=0)
    p.add_argument('--fsdp-devices', type=int, choices=[4, 8], default=8)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    cfg = dataclasses.replace(configure(a.arm, a.stage, fsdp_devices=a.fsdp_devices), resume=a.resume)
    native = native_launcher()
    if a.mode == 'train':
        if socket.gethostname() != 'deepx-a100-40g-3':
            raise ValueError('Pilot queue is currently scoped to A100-3')
        if not Path(cfg.weight_loader.params_path).exists():
            raise FileNotFoundError(cfg.weight_loader.params_path)
    old_build = native.eae_config.build_config
    def build(**kwargs):
        original, _ = old_build(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[native.eae_config.CONFIG_NAME] = cfg
        return original, cfg
    native.eae_config.build_config = build
    native.install_observation_adapter()
    native.install_data_adapter()
    if a.arm == 'weighted':
        from frame_weights import install
        install()
    # Same CPU-only progress throttling as approved scale-up; no gradient change.
    if a.mode == 'train':
        spec = importlib.util.spec_from_file_location('small_pilots_progress_throttle',
            ROOT/'training/scaleup_20261104/launch.py')
        throttle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(throttle)
        throttle.install_progress_write_throttle()
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ['EAE_STEPS_DIR'] = str(ROOT/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM'] = str(ROOT/'features/siglip_base_meanpool/lowdim.npz')
    os.environ.setdefault('CRAFT_PROGRESS_PATH', str(HERE/'runtime/metrics'/
        (a.arm+'_'+a.stage+('_smoke50' if a.smoke_steps else ''))/'STEP.json'))
    args = ['--mode', a.mode, '--variant', 'check', '--stage', 'B',
            '--exp-name', cfg.exp_name, '--cf-demos', str(native.CF), '--cf-fraction', '.25']
    if a.smoke_steps:
        args += ['--smoke-steps', str(a.smoke_steps)]
    return native.eae_config.main(args)


if __name__ == '__main__':
    main()
