"""Approved coverage/seed/query/optimizer trials over the frozen FM trainer.

CPU configuration inspection is the default. Data recipes come from immutable
manifests; S1 loads B0, main loads S1 parameters and creates a fresh optimizer.
"""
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
SCALE = ROOT / 'training/scaleup_20261104'
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
_NATIVE = None
_H20_BOUND = None


def _recipe(name, dataset, arm='bottleneck', seed=42, queries=32,
            query_lr_multiplier=1.0, optimizer='adamw'):
    return dict(name=name, dataset=dataset, arm=arm, seed=seed, queries=queries,
                query_lr_multiplier=query_lr_multiplier, optimizer=optimizer)


JOBS = {r['name']: r for r in [
    _recipe('curve4_20261109_plain_s42', 'curve4', arm='plain'),
    _recipe('curve4_20261109_bn_s42', 'curve4'),
    _recipe('curveall_20261109_plain_s42', 'curveall', arm='plain'),
    _recipe('curveall_20261109_bn_s42', 'curveall'),
    _recipe('small8_20261109_plain_s43', 'small8', arm='plain', seed=43),
    _recipe('small8_20261109_bn_s43', 'small8', seed=43),
    _recipe('qsweep_20261109_bn16_s42', 'small8', queries=16),
    _recipe('qsweep_20261109_bn64_s42', 'small8', queries=64),
    _recipe('qlr3_20261109_bn32_s42', 'small8', query_lr_multiplier=3.0),
    _recipe('muon_20261109_bn32_s42', 'small8', optimizer='muon'),
]}


def load_job(value):
    if isinstance(value, str):
        return dict(JOBS[value])
    job = dict(value)
    name = job.get('name', job.get('job_name'))
    if name not in JOBS:
        raise ValueError('Unknown approved training job: ' + str(name))
    expected = JOBS[name]
    for field, approved in expected.items():
        if field in job and job[field] != approved:
            raise ValueError(f'{name}: {field} differs from approved recipe')
    return dict(expected, **{k: v for k, v in job.items() if k not in expected})


def native_launcher():
    global _NATIVE
    if _NATIVE is None:
        spec = importlib.util.spec_from_file_location('coverage_frozen_recovery',
            ROOT / 'training/craft_20261102_gpu_recovery/launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE = module.build_launcher()
    return _NATIVE


def h20_bootstrap():
    global _NATIVE, _H20_BOUND
    if _H20_BOUND is None:
        sys.path.insert(0, str(ROOT / 'training/small_pilots_20261105'))
        import h20_launch
        _H20_BOUND = h20_launch.bindings()
        _, _NATIVE = h20_launch.bootstrap(_H20_BOUND)
    return _H20_BOUND


def configure(job, stage, *, fsdp_devices=8, checkpoint_root=None):
    job = load_job(job)
    if stage not in ('s1', 'main') or fsdp_devices not in (4, 8):
        raise ValueError('Expected s1/main and four/eight FSDP devices')
    native = native_launcher()
    names = {'s1': job['name'] + '_s1', 'control': job['name']}
    native.NAMES = names
    cfg = native.configure('s1' if stage == 's1' else 'control', smoke=0, aux_samples=16)
    sys.path.insert(0, str(SCALE))
    from scale_model import ScaleModelConfig
    from openpi.training.weight_loaders import CheckpointWeightLoader
    model_fields = dataclasses.asdict(cfg.model)
    model_fields.update(ck_nce_w=0., ck_progress_w=0., ck_done_w=0., ck_pc_w=0.,
                        craft_fm_only=True, craft_skill_queries=job['queries'],
                        craft_state_queries=job['queries'])
    model = ScaleModelConfig(**model_fields,
        scale_interface='raw_prefix' if job['arm'] == 'plain' else 'bottleneck')
    checkpoint_root = Path(checkpoint_root or ROOT / 'checkpoints')
    init = native.B0 if stage == 's1' else (
        checkpoint_root / 'pi05_aloha_full_base' / names['s1'] / '1000/params')
    if job['arm'] == 'plain':
        loader = CheckpointWeightLoader(str(init))
    else:
        loader = dataclasses.replace(cfg.weight_loader, params_path=str(init),
            base_init=stage == 's1', seed=job['seed'],
            query_mean_path=str(SCALE / 'query_init_mean.npy'))
    optimizer = cfg.optimizer
    if job['query_lr_multiplier'] != 1:
        from query_optimizer import QueryLRMultiplier
        optimizer = QueryLRMultiplier(base=optimizer, multiplier=job['query_lr_multiplier'])
    if job['optimizer'] == 'muon':
        from muon_optimizer import MuonAdamW
        optimizer = MuonAdamW()
    return dataclasses.replace(cfg, model=model, weight_loader=loader, optimizer=optimizer,
        seed=job['seed'], exp_name=names['s1'] if stage == 's1' else names['control'],
        fsdp_devices=fsdp_devices, batch_size=64, checkpoint_base_dir=str(checkpoint_root),
        resume=False, overwrite=False, save_interval=1000 if stage == 's1' else 3999,
        keep_period=1000, num_train_steps=1000 if stage == 's1' else 9000)


def install_save_schedule(trainer, stage):
    wanted = {1000} if stage == 's1' else {4000, 9000}
    original = trainer._checkpoints.save_state

    def save(manager, train_state, data_loader, loop_step):
        count = int(train_state.step)
        return original(manager, train_state, data_loader, count) if count in wanted else None

    trainer._checkpoints.save_state = save
    return trainer


def smoke_config(cfg, steps, *, runtime_root):
    if steps != 50:
        raise ValueError('Exploration smoke is the approved 50 steps')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    return dataclasses.replace(cfg, exp_name=f'{cfg.exp_name}_smoke50_{stamp}',
        num_train_steps=50, log_interval=1, save_interval=10000,
        checkpoint_base_dir=str(Path(runtime_root) / 'smoke_checkpoints'),
        resume=False, overwrite=False)


def manifest_path_for(job):
    supplied = job.get('manifest', job.get('data_manifest'))
    return Path(supplied) if supplied else HERE / 'data_manifests' / (job['dataset'] + '.json')


def resolve_manifest(manifest, bound=None):
    """Resolve the CLI pack as well as the image view's original source packs."""
    mapping = json.loads(os.environ.get('COVERAGE_SOURCE_MAP', '{}'))
    result = dict(manifest)
    if bound:
        mapping.setdefault(str(native_launcher().CF), bound['cf_demos'])
        result.update(steps_dir=bound['steps_dir'], lowdim=bound['lowdim'])
    result['cf_demos'] = mapping.get(result['cf_demos'], result['cf_demos'])
    os.environ['COVERAGE_SOURCE_MAP'] = json.dumps(mapping)
    return result


def description(cfg, job, stage, manifest_path, manifest, smoke_steps):
    return dict(name=job['name'], stage=stage, smoke_steps=smoke_steps,
        exp_name=cfg.exp_name, arm=job['arm'], dataset=job['dataset'], seed=cfg.seed,
        batch_size=cfg.batch_size, fsdp_devices=cfg.fsdp_devices,
        num_train_steps=cfg.num_train_steps, checkpoint_dir=str(cfg.checkpoint_dir),
        init=cfg.weight_loader.params_path, optimizer_reset=not cfg.resume,
        stage_boundary_optimizer_reset=True,
        loader=type(cfg.weight_loader).__name__,
        base_init=getattr(cfg.weight_loader, 'base_init', None),
        query_seed=getattr(cfg.weight_loader, 'seed', None),
        query_count=job['queries'] if job['arm'] != 'plain' else 0,
        query_lr_multiplier=job['query_lr_multiplier'], optimizer=dataclasses.asdict(cfg.optimizer),
        optimizer_class=type(cfg.optimizer).__name__,
        lr_schedule=dataclasses.asdict(cfg.lr_schedule), ema_decay=cfg.ema_decay,
        model_class=type(cfg.model).__name__, scale_interface=cfg.model.scale_interface,
        craft_fm_only=cfg.model.craft_fm_only,
        auxiliary_weights={k: getattr(cfg.model, k) for k in
                           ['ck_nce_w', 'ck_progress_w', 'ck_done_w', 'ck_pc_w']},
        manifest=str(manifest_path), cf_demos=manifest['cf_demos'],
        cf_fraction=manifest['cf_fraction'], sampler=manifest.get('sampler', 'native'),
        requested_checkpoints=[] if smoke_steps else ([1000] if stage == 's1' else [4000, 9000]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--job', choices=list(JOBS))
    group.add_argument('--job-config', type=Path)
    p.add_argument('--stage', choices=['s1', 'main'], default='s1')
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--fsdp-devices', type=int, choices=[4, 8], default=8)
    p.add_argument('--checkpoint-root', type=Path)
    p.add_argument('--runtime-root', type=Path)
    p.add_argument('--smoke-steps', type=int, choices=[0, 50], default=0)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    job = load_job(json.loads(args.job_config.read_text()) if args.job_config else args.job)
    manifest_path = args.manifest or manifest_path_for(job)
    manifest = json.loads(manifest_path.read_text())
    if abs(float(manifest['cf_fraction']) - .25) > 1e-12:
        raise ValueError('Approved recipes use 25% CF and 75% standard data')
    is_h20 = socket.gethostname().startswith('dsw-')
    bound = h20_bootstrap() if is_h20 else None
    checkpoint_root = args.checkpoint_root or (SHARED / 'checkpoints' if is_h20 else ROOT / 'checkpoints')
    runtime_root = args.runtime_root or (SHARED / 'training/coverage_20261109/runtime' if is_h20 else HERE / 'runtime')
    cfg = configure(job, args.stage, fsdp_devices=args.fsdp_devices, checkpoint_root=checkpoint_root)
    if bound:
        cfg = dataclasses.replace(cfg, assets_base_dir=bound['assets'])
    manifest = resolve_manifest(manifest, bound)
    cfg = dataclasses.replace(cfg, resume=args.resume)
    if args.smoke_steps:
        if args.resume:
            raise ValueError('Smoke creates an isolated run; resume applies to formal stages only')
        cfg = smoke_config(cfg, args.smoke_steps, runtime_root=runtime_root)
    report = description(cfg, job, args.stage, manifest_path, manifest, args.smoke_steps)
    print(json.dumps(report, indent=2), flush=True)
    if args.mode == 'inspect':
        return report
    if not (socket.gethostname().startswith('deepx-a100-40g-') or is_h20):
        raise RuntimeError('Training requires an authorized A100 or H20 node')
    if manifest.get('status') != 'READY':
        raise RuntimeError('Data manifest is not READY: ' + str(manifest_path))
    for field in ['cf_demos', 'steps_dir', 'lowdim']:
        if not Path(manifest[field]).exists():
            raise FileNotFoundError(manifest[field])
    if not Path(cfg.weight_loader.params_path).exists():
        raise FileNotFoundError(cfg.weight_loader.params_path)
    native = native_launcher()
    metrics = runtime_root / 'metrics' / cfg.exp_name
    os.environ['CRAFT_PROGRESS_PATH'] = str(metrics / 'STEP.json')
    if bound:
        os.environ['JAX_COMPILATION_CACHE_DIR'] = str(SHARED / 'cache/jax')
    spec = importlib.util.spec_from_file_location('coverage_progress_throttle', SCALE / 'launch.py')
    throttle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(throttle)
    throttle.install_progress_write_throttle()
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
        if name == 'train' and not args.smoke_steps:
            return install_save_schedule(trainer, args.stage)
        return trainer

    native.eae_config.import_script = import_script
    native.install_observation_adapter()
    native.install_data_adapter()
    # Dataset resolver installs virtual-pack support (source image arrays are
    # existing physical shared files). Keep the native small8 sampling intact.
    from data_prepare import install as install_data
    install_data(manifest_path)
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ['EAE_STEPS_DIR'] = manifest['steps_dir']
    os.environ['EAE_LOWDIM'] = manifest['lowdim']
    metrics.mkdir(parents=True, exist_ok=True)
    receipt = metrics / ('LAUNCH_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.json')
    report.update(host=socket.gethostname(),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        progress_path=os.environ['CRAFT_PROGRESS_PATH'])
    receipt.write_text(json.dumps(report, indent=2) + '\n')
    command = ['--mode', 'train', '--variant', 'check', '--stage', 'B',
        '--exp-name', cfg.exp_name, '--cf-demos', manifest['cf_demos'],
        '--cf-fraction', str(manifest['cf_fraction'])]
    # cfg already includes isolated smoke paths and the exact 50-update budget;
    # do not let the older CLI rename it a second time.
    return native.eae_config.main(command)


if __name__ == '__main__':
    main()
