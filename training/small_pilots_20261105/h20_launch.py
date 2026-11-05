"""H20 four-GPU pilots; frozen bottleneck math, shared physical storage."""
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
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
NAMES = {arm: 'sep2x2_20261105_'+name+'_s42' for arm,name in [('p','plain'),('c','componly'),('s','seponly')]}
NAMES['moda']='moda_20261105_branchw_s42'


def bindings():
    return json.loads((HERE/'H20_BINDINGS.json').read_text())


def bootstrap(bound):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT/'training'))
    import eae_config
    # Source/data locations are pinned by the deployment CPU probe. They are
    # existing shared physical files, not newly symlinked home mirrors.
    eae_config.POLICY = Path(bound['policy_source'])
    eae_config.RUN = SHARED
    eae_config.CONTROL = Path(bound['control_root'])
    original_prepare = eae_config.prepare_imports

    def prepare():
        original_prepare()
        os.environ['HF_LEROBOT_HOME'] = bound['lerobot']
        os.environ['HF_DATASETS_CACHE'] = bound['datasets_cache']

    eae_config.prepare_imports = prepare
    def source_receipt():
        manifest_path = HERE/'H20_SOURCE_MANIFEST.json'
        manifest = json.loads(manifest_path.read_text())
        for relative, digest in manifest['files'].items():
            source = Path(bound['policy_source'])/relative
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Pilot OpenPI source changed: '+relative)
        return dict(manifest['source'], pilot_source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    eae_config.source_receipt = source_receipt
    prepare()
    import launch as old
    native = old.native_launcher()
    native.B0 = Path(bound['b0_params'])
    return eae_config, native


def configure(arm, stage, bound):
    eae_config, native = bootstrap(bound)
    exp = NAMES[arm] + ('_s1' if stage == 's1' else '')
    native.NAMES = dict(s1=NAMES[arm]+'_s1', control=NAMES[arm])
    cfg = native.configure('s1' if stage == 's1' else 'control', smoke=0, aux_samples=16)
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model,
        ck_nce_w=0.,ck_progress_w=0.,ck_done_w=0.,ck_pc_w=0.,craft_fm_only=True))
    if arm == 'c':
        from pilot_model import CompressionOnlyConfig
        cfg = dataclasses.replace(cfg, model=CompressionOnlyConfig(**dataclasses.asdict(cfg.model)))
    elif arm == 'p':
        sys.path.insert(0,str(ROOT/'training/scaleup_20261104'))
        from scale_model import ScaleModelConfig
        cfg = dataclasses.replace(cfg, model=ScaleModelConfig(**dataclasses.asdict(cfg.model),scale_interface='raw_prefix'))
    elif arm=='s':
        sys.path.insert(0,str(ROOT/'training/sep2x2_20261105'))
        from seponly_model import SeparationOnlyConfig,SeparationDataFactory
        cfg = dataclasses.replace(cfg,model=SeparationOnlyConfig(**dataclasses.asdict(cfg.model)),data=SeparationDataFactory(cfg.data))
    init = bound['b0_params'] if stage == 's1' else str(SHARED/'checkpoints/pi05_aloha_full_base'/(NAMES[arm]+'_s1')/'1000/params')
    from openpi.training.weight_loaders import CheckpointWeightLoader
    loader=(dataclasses.replace(cfg.weight_loader,seed=42,params_path=init,
        query_mean_path=str(HERE/'query_init_mean.npy')) if arm in ('c','moda') else CheckpointWeightLoader(init))
    cfg = dataclasses.replace(cfg, seed=42, fsdp_devices=4, batch_size=64,
        exp_name=exp, num_train_steps=1000 if stage == 's1' else 4000,
        checkpoint_base_dir=str(SHARED/'checkpoints'), assets_base_dir=bound['assets'],
        weight_loader=loader, resume=False)
    return eae_config, native, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=list(NAMES), required=True)
    parser.add_argument('--stage', choices=['s1', 'main'], default='s1')
    parser.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    parser.add_argument('--smoke-steps', type=int, choices=[0, 50], default=0)
    args = parser.parse_args()
    bound = bindings()
    eae_config, native, cfg = configure(args.arm, args.stage, bound)
    if args.mode == 'train':
        if not socket.gethostname().startswith('dsw-'):
            raise RuntimeError('These pilots are scoped to H20, never A100')
        for path in [cfg.weight_loader.params_path, bound['cf_demos'], bound['lerobot'], bound['assets']]:
            if not Path(path).exists():
                raise FileNotFoundError(path)
    # Each stage builds fresh optimizer state; main loads S1 params only.
    original = eae_config.build_config

    def build(**kwargs):
        upstream_cfg, _ = original(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return upstream_cfg, cfg

    eae_config.build_config = build
    native.install_observation_adapter()
    if args.arm=='s':
        from seponly_model import install_observation_adapter
        install_observation_adapter()
    native.install_data_adapter()
    if args.arm=='moda':
        from moda_data import install
        install()
    if args.mode == 'train':
        spec = importlib.util.spec_from_file_location('pilot_progress_throttle', ROOT/'training/scaleup_20261104/launch.py')
        throttle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(throttle)
        throttle.install_progress_write_throttle()
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ.update(EAE_STEPS_DIR=bound['steps_dir'], EAE_LOWDIM=bound['lowdim'],
                      HF_LEROBOT_HOME=bound['lerobot'], HF_DATASETS_CACHE=bound['datasets_cache'],
                      JAX_COMPILATION_CACHE_DIR=str(SHARED/'cache/jax'),
                      TMPDIR='/tmp')
    (SHARED/'launch_receipts').mkdir(parents=True, exist_ok=True)
    report = dict(arm=args.arm, stage=args.stage, smoke_steps=args.smoke_steps,
        seed=cfg.seed, query_seed=getattr(cfg.weight_loader,'seed',None), batch_size=cfg.batch_size,
        fsdp_devices=cfg.fsdp_devices, num_train_steps=cfg.num_train_steps,
        lr_schedule=dataclasses.asdict(cfg.lr_schedule), ema_decay=cfg.ema_decay,
        init=cfg.weight_loader.params_path, checkpoint_dir=str(cfg.checkpoint_dir),
        query_mean_sha256=hashlib.sha256((HERE/'query_init_mean.npy').read_bytes()).hexdigest(),
        cf_demos=bound['cf_demos'], cf_fraction=.25, optimizer_reset=True,
        model_class=type(cfg.model).__name__, craft_fm_only=cfg.model.craft_fm_only)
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
