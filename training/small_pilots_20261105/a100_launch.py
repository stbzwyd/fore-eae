"""A100 execution of the approved small-data recipe; reuse existing local data."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h20_launch as shared


def bindings():
    return json.loads((HERE/'A100_BINDINGS.json').read_text())


def bootstrap(bound):
    sys.path.insert(0, str(ROOT/'training'))
    import eae_config
    eae_config.prepare_imports()
    import launch as pilot
    native = pilot.native_launcher()
    native.B0 = Path(bound['b0_params'])
    return eae_config, native


def configure(arm, stage, fsdp_devices=8):
    shared.SHARED = ROOT
    shared.bootstrap = bootstrap
    eae_config, native, cfg = shared.configure(arm, stage, bindings())
    return eae_config, native, dataclasses.replace(cfg, fsdp_devices=fsdp_devices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=list(shared.NAMES), required=True)
    parser.add_argument('--stage', choices=['s1', 'main'], default='s1')
    parser.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    parser.add_argument('--smoke-steps', type=int, choices=[0, 50], default=0)
    parser.add_argument('--fsdp-devices', type=int, choices=[4, 8], default=8)
    args = parser.parse_args()
    bound = bindings()
    eae_config, native, cfg = configure(args.arm, args.stage, args.fsdp_devices)
    if args.mode == 'train':
        if socket.gethostname() not in ('deepx-a100-40g-1', 'deepx-a100-40g-2', 'deepx-a100-40g-3'):
            raise RuntimeError('A100 launcher must run on the A100 cluster')
        for value in (cfg.weight_loader.params_path, bound['cf_demos'], bound['lerobot'], bound['assets']):
            if not Path(value).exists():
                raise FileNotFoundError(value)
    original = eae_config.build_config

    def build(**kwargs):
        upstream_cfg, _ = original(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return upstream_cfg, cfg

    eae_config.build_config = build
    native.install_observation_adapter()
    if args.arm == 's':
        from seponly_model import install_observation_adapter
        install_observation_adapter()
    native.install_data_adapter()
    if args.arm == 'moda':
        from moda_data import install
        install()
    if args.mode == 'train':
        spec = importlib.util.spec_from_file_location('a100_pilot_progress_throttle', ROOT/'training/scaleup_20261104/launch.py')
        throttle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(throttle)
        throttle.install_progress_write_throttle()
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ.update(EAE_STEPS_DIR=bound['steps_dir'], EAE_LOWDIM=bound['lowdim'],
        HF_LEROBOT_HOME=bound['lerobot'], HF_DATASETS_CACHE=bound['datasets_cache'],
        JAX_COMPILATION_CACHE_DIR=str(ROOT/'cache/jax_small_pilots_20261105'), TMPDIR='/tmp')
    report = dict(arm=args.arm, stage=args.stage, smoke_steps=args.smoke_steps,
        seed=cfg.seed, query_seed=getattr(cfg.weight_loader, 'seed', None),
        batch_size=cfg.batch_size, fsdp_devices=cfg.fsdp_devices, num_train_steps=cfg.num_train_steps,
        lr_schedule=dataclasses.asdict(cfg.lr_schedule), ema_decay=cfg.ema_decay,
        init=cfg.weight_loader.params_path, checkpoint_dir=str(cfg.checkpoint_dir),
        query_mean_sha256=hashlib.sha256((HERE/'query_init_mean.npy').read_bytes()).hexdigest(),
        cf_demos=bound['cf_demos'], cf_fraction=.25, optimizer_reset=True,
        model_class=type(cfg.model).__name__, craft_fm_only=cfg.model.craft_fm_only,
        check_losses={k:getattr(cfg.model,k) for k in ('ck_nce_w','ck_progress_w','ck_done_w','ck_pc_w')})
    print(json.dumps(report), flush=True)
    if args.mode == 'inspect':
        return
    command = ['--mode', 'train', '--variant', 'check', '--stage', 'B', '--exp-name', cfg.exp_name,
        '--cf-demos', bound['cf_demos'], '--cf-fraction', '.25']
    if args.smoke_steps:
        command += ['--smoke-steps', str(args.smoke_steps)]
    return eae_config.main(command)


if __name__ == '__main__':
    main()
