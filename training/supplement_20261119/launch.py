"""Matched wrist-supplement/control continuations of the expanded bottleneck."""
import argparse
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE = ROOT / 'training/scaleup_20261104'
SOURCE = ROOT / 'checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000/params'
sys.path.insert(0, str(SCALE))
spec = importlib.util.spec_from_file_location('wrist_scaleup_recipe', SCALE / 'launch.py')
scale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scale)


def configure(arm, fsdp_devices=8, *, smoke=False, run_dir=None):
    if arm not in ('sup_s42', 'ctrl_s42') or fsdp_devices not in (4, 8):
        raise ValueError('Expected sup_s42 or ctrl_s42 on four or eight GPUs')
    cfg = scale.configure('bottleneck', 'main', fsdp_devices=fsdp_devices)
    name = 'wrist_supplement_20261119_' + arm
    updates = 50 if smoke else 3000
    if smoke and run_dir is None:
        raise ValueError('The smoke test needs its own checkpoint directory')
    cfg = dataclasses.replace(cfg, exp_name=name, num_train_steps=updates, save_interval=3000,
                              keep_period=None, log_interval=10,
                              checkpoint_base_dir=str(run_dir / 'smoke_checkpoints') if smoke else cfg.checkpoint_base_dir,
                              lr_schedule=dataclasses.replace(cfg.lr_schedule, warmup_steps=200, decay_steps=3000,
                                                              peak_lr=2.5e-5, decay_lr=1e-6))
    if arm == 'ctrl_s42':
        return dataclasses.replace(cfg, weight_loader=dataclasses.replace(
            cfg.weight_loader, params_path=str(SOURCE), base_init=False))
    from supplement_model import SupplementConfig, SupplementWeightLoader
    from alpha_optimizer import GateAdamW
    return dataclasses.replace(cfg, model=SupplementConfig(**dataclasses.asdict(cfg.model)),
                               weight_loader=SupplementWeightLoader(str(SOURCE)), optimizer=GateAdamW(cfg.optimizer))


def data_binding():
    manifest = json.loads(scale.MANIFEST.read_text())
    ready_path = Path(manifest['cf_demos']) / 'DATA_READY.json'
    ready = json.loads(ready_path.read_text())
    if (ready['status'] != 'READY' or Path(ready['cf_path']) != ready_path.parent
            or manifest['cf_fraction'] != .25 or manifest['standard_fraction'] != .75
            or ready['motion_pair_sampling_fraction_target'] != manifest['motion_pair_sampling_fraction']):
        raise ValueError('Expanded data receipt differs from the training recipe')
    return manifest, hashlib.sha256(ready_path.read_bytes()).hexdigest()


def install_logging(trainer, run_dir, *, supplement, smoke):
    if smoke:
        # A smoke test updates real parameters but contributes no weights to the subsequent arms.
        trainer._checkpoints.save_state = lambda *args, **kwargs: None
    if not supplement:
        return trainer
    jax = trainer.jax
    target = trainer.train_step

    class GateTelemetry:
        def __getattr__(self, name):
            return getattr(jax, name)

        def jit(self, fn, *args, **kwargs):
            compiled = jax.jit(fn, *args, **kwargs)
            if not (isinstance(fn, functools.partial) and fn.func is target):
                return compiled

            def step(*args, **kwargs):
                state, info = compiled(*args, **kwargs)
                update = int(jax.device_get(state.step))
                if update == 1 or update % 100 == 0 or (smoke and update == 50):
                    alpha = float(jax.device_get(state.params['supp_alpha'].value))
                    tanh = math.tanh(alpha)
                    record = dict(update=update, supp_alpha=alpha, tanh_supp_alpha=tanh)
                    if update == 1000:
                        record['below_abs_0p05_at_1000'] = abs(tanh) < .05
                    with (run_dir / 'ALPHA.jsonl').open('a') as f:
                        print(json.dumps(record, allow_nan=False), file=f)
                return state, info
            return step
    trainer.jax = GateTelemetry()
    return trainer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=('sup_s42', 'ctrl_s42'), required=True)
    p.add_argument('--mode', choices=('inspect', 'smoke', 'train'), default='inspect')
    p.add_argument('--fsdp-devices', type=int, choices=(4, 8), default=8)
    p.add_argument('--run-dir', type=Path)
    args = p.parse_args()
    smoke = args.mode == 'smoke'
    if smoke and (args.arm != 'sup_s42' or args.fsdp_devices != 8):
        p.error('T3 uses sup_s42 on eight GPUs')
    if args.mode != 'inspect' and args.run_dir is None:
        p.error('Every training attempt requires a unique --run-dir')
    run_dir = args.run_dir.resolve() if args.run_dir else None
    if args.mode != 'inspect' and socket.gethostname() != 'deepx-a100-40g-1':
        p.error('The two continuations run on A100-1')
    cfg = configure(args.arm, args.fsdp_devices, smoke=smoke, run_dir=run_dir)
    manifest, digest = data_binding()
    receipt = dict(arm=args.arm, mode=args.mode, model=type(cfg.model).__name__, source=str(SOURCE),
                   checkpoint_dir=str(cfg.checkpoint_dir), steps=cfg.num_train_steps, seed=cfg.seed,
                   devices=cfg.fsdp_devices, batch_size=cfg.batch_size, ema=cfg.ema_decay,
                   optimizer=repr(cfg.optimizer), lr=repr(cfg.lr_schedule), fm_only=cfg.model.craft_fm_only,
                   cf_pack=manifest['cf_demos'], data_receipt_sha256=digest, cf_fraction=manifest['cf_fraction'])
    if args.mode == 'inspect':
        print(json.dumps(receipt, indent=2))
        return
    import jax
    if jax.default_backend() != 'gpu' or jax.local_device_count() != args.fsdp_devices:
        raise RuntimeError(f'Expected {args.fsdp_devices} GPUs, got {jax.local_devices()}')
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'CONFIG.json').open('x') as f:
        print(json.dumps(receipt, indent=2), file=f)
    os.environ['CRAFT_PROGRESS_PATH'] = str(run_dir / 'STEP.json')
    native = scale.native_launcher()
    original_build = native.eae_config.build_config
    def build(**kwargs):
        original, _ = original_build(**kwargs)
        from openpi.training import config
        config._CONFIGS_DICT[native.eae_config.CONFIG_NAME] = cfg
        return original, cfg
    native.eae_config.build_config = build
    original_import = native.eae_config.import_script
    def import_script(name):
        trainer = original_import(name)
        if name == 'train':
            install_logging(trainer, run_dir, supplement=args.arm == 'sup_s42', smoke=smoke)
        return trainer
    native.eae_config.import_script = import_script
    native.install_observation_adapter()
    native.install_data_adapter()
    from scale_data import install
    install()
    scale.install_progress_write_throttle()
    scale.data_environment(manifest)
    native.eae_config.main(['--mode', 'train', '--variant', 'check', '--stage', 'B', '--exp-name', cfg.exp_name,
                            '--cf-demos', manifest['cf_demos'], '--cf-fraction', str(manifest['cf_fraction'])])
    last = json.loads((run_dir / 'STEP.json').read_text())
    if last['step'] != cfg.num_train_steps or not last['finite']:
        raise RuntimeError(f'Incomplete trainer progress at {last["step"]}')
    checkpoint = cfg.checkpoint_dir / str(cfg.num_train_steps)
    if not smoke and not (checkpoint / 'params/_METADATA').is_file():
        raise RuntimeError(f'Missing final parameters {checkpoint}')
    value = None
    if args.arm == 'sup_s42':
        record = json.loads((run_dir / 'ALPHA.jsonl').read_text().splitlines()[-1])
        if record['update'] != cfg.num_train_steps:
            raise RuntimeError('Missing final gate observation')
        value = record['tanh_supp_alpha']
    finished = dict(status='PASS', arm=args.arm, mode=args.mode, steps=cfg.num_train_steps,
                    checkpoint=None if smoke else str(checkpoint), tanh_supp_alpha=value, finite=True)
    tmp = run_dir / 'FINISHED.pending'
    tmp.write_text(json.dumps(finished, indent=2, allow_nan=False) + '\n')
    tmp.replace(run_dir / 'FINISHED.json')


if __name__ == '__main__':
    main()
