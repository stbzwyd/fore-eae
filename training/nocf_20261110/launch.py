"""R1: matched plain/bottleneck FM training with strictly no CF dataset."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COVERAGE = ROOT / 'training/coverage_20261109'
H20_2 = 'dsw-256309-594799c9bb-hrf9t'
sys.path.append(str(COVERAGE))
spec = importlib.util.spec_from_file_location('nocf_coverage_launcher', COVERAGE / 'launch.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
native_launcher = c.native_launcher

JOBS = {
    f'nocf_20261110_{arm}_s42': c._recipe(
        f'nocf_20261110_{arm}_s42',
        'nocf',
        arm='plain' if arm == 'plain' else 'bottleneck',
        seed=42,
    )
    for arm in ('plain', 'bn')
}
# Local process only; coverage workers load coverage/launch.py in their own process.
c.JOBS.update(JOBS)


def configure(name, stage, **kwargs):
    if name not in JOBS:
        raise ValueError(name)
    return c.configure(name, stage, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', choices=list(JOBS), required=True)
    p.add_argument('--stage', choices=['s1', 'main'], default='s1')
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--manifest', type=Path, default=HERE / 'DATA_MANIFEST.json')
    p.add_argument('--fsdp-devices', type=int, choices=[4], default=4)
    p.add_argument('--smoke-steps', type=int, choices=[0, 50], default=0)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    if manifest.get('status') != 'READY':
        raise RuntimeError('DATA_MANIFEST is not READY')
    if manifest['cf_fraction'] != 0 or manifest['cf_demos'] is not None:
        raise ValueError('R1 requires absent CF source and exactly zero fraction')
    is_h20 = socket.gethostname().startswith('dsw-')
    bound = c.h20_bootstrap() if is_h20 else None
    checkpoint_root = c.SHARED / 'checkpoints' if is_h20 else ROOT / 'checkpoints'
    runtime = HERE / 'runtime'
    cfg = configure(a.job, a.stage, fsdp_devices=4, checkpoint_root=checkpoint_root)
    if bound:
        cfg = dataclasses.replace(cfg, assets_base_dir=bound['assets'])
    if a.smoke_steps:
        cfg = c.smoke_config(cfg, 50, runtime_root=runtime)
    actual_manifest = dict(
        manifest,
        steps_dir=bound['steps_dir'] if bound else manifest['steps_dir'],
        lowdim=bound['lowdim'] if bound else manifest['lowdim'],
        sampler=manifest.get('sampler', 'native_base_only'),
    )
    report = c.description(cfg, JOBS[a.job], a.stage, a.manifest, actual_manifest, a.smoke_steps)
    report.update(
        base_fraction=1.0,
        cf_dataset_constructed=False,
        actual_cf_audit='Every consumed batch is checked; first 200 batches recorded',
        base_data=bound['lerobot'] if bound else manifest['base_data'],
        source_comparison='Matched small8 same-arm s43; explicit seed43->42; cf_fraction 0.25->0',
        host_pin=H20_2,
    )
    print(json.dumps(report, indent=2), flush=True)
    if a.mode == 'inspect':
        return report
    if socket.gethostname() != H20_2:
        raise RuntimeError('R1 is allocated only to H20-2')
    if bound is None:
        raise RuntimeError('H20 bindings missing')
    native = c.native_launcher()
    for path in (cfg.weight_loader.params_path, actual_manifest['steps_dir'], actual_manifest['lowdim'], bound['lerobot']):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    metrics = runtime / 'metrics' / cfg.exp_name
    metrics.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CRAFT_PROGRESS_PATH=str(metrics / 'STEP.json'),
        NOCF_AUDIT_PATH=str(metrics / 'CF_SAMPLE_AUDIT.json'),
        JAX_COMPILATION_CACHE_DIR=str(c.SHARED / 'cache/jax'),
        EAE_STEPS_DIR=actual_manifest['steps_dir'],
        EAE_LOWDIM=actual_manifest['lowdim'],
    )
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    old_build = native.eae_config.build_config

    def build(**kwargs):
        original, _ = old_build(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[native.eae_config.CONFIG_NAME] = cfg
        return original, cfg

    native.eae_config.build_config = build
    old_import = native.eae_config.import_script

    def import_script(name):
        trainer = old_import(name)
        if name == 'train' and not a.smoke_steps:
            trainer = c.install_save_schedule(trainer, a.stage)
        return trainer

    native.eae_config.import_script = import_script
    native.install_observation_adapter()
    native.install_data_adapter()
    from zero_cf_data import install
    install()
    throttle_spec = importlib.util.spec_from_file_location('nocf_progress_throttle', c.SCALE / 'launch.py')
    throttle = importlib.util.module_from_spec(throttle_spec)
    throttle_spec.loader.exec_module(throttle)
    throttle.install_progress_write_throttle()
    report.update(
        host=socket.gethostname(),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        progress_path=os.environ['CRAFT_PROGRESS_PATH'],
    )
    (metrics / ('LAUNCH_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.json')).write_text(
        json.dumps(report, indent=2) + '\n'
    )
    # Omit --cf-demos entirely. The frozen loader creates no MixtureDataset.
    return native.eae_config.main([
        '--mode', 'train', '--variant', 'check', '--stage', 'B',
        '--exp-name', cfg.exp_name, '--cf-fraction', '0',
    ])


if __name__ == '__main__':
    main()
