"""CPU inspection by default; new matched scale-up recipes, no legacy edits."""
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
MANIFEST = HERE/'DATA_MANIFEST.json'
NAMES = {arm: dict(s1=f'scaleup_20261104_{label}_s1_s42',
                   main=f'scaleup_20261104_{label}_s42')
         for arm, label in [('fm', 'plain'), ('bottleneck', 'bottleneck')]}
_NATIVE = None


def native_launcher():
    global _NATIVE
    if _NATIVE is None:
        spec = importlib.util.spec_from_file_location('scale_frozen_recovery',
            ROOT/'training/craft_20261102_gpu_recovery/launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE = module.build_launcher()
    return _NATIVE


def configure(arm, stage, *, fsdp_devices=8, checkpoint_root=None):
    native = native_launcher()
    native.NAMES = dict(s1=NAMES[arm]['s1'], control=NAMES[arm]['main'])
    cfg = native.configure('s1' if stage == 's1' else 'control', smoke=0, aux_samples=16)
    from scale_model import ScaleModelConfig
    from openpi.training.weight_loaders import CheckpointWeightLoader
    model = ScaleModelConfig(**dataclasses.asdict(cfg.model),
                            scale_interface='raw_prefix' if arm == 'fm' else 'bottleneck')
    model = dataclasses.replace(model, ck_nce_w=0., ck_progress_w=0., ck_done_w=0.,
                               ck_pc_w=0., craft_fm_only=True)
    checkpoint_root = Path(checkpoint_root or ROOT/'checkpoints')
    init = native.B0 if stage == 's1' else checkpoint_root/'pi05_aloha_full_base'/NAMES[arm]['s1']/'1000/params'
    loader = (CheckpointWeightLoader(str(init)) if arm == 'fm' else
              dataclasses.replace(cfg.weight_loader, params_path=str(init), seed=42,
                                  query_mean_path=str(HERE/'query_init_mean.npy')))
    return dataclasses.replace(cfg, model=model, weight_loader=loader, seed=42,
        exp_name=NAMES[arm][stage], fsdp_devices=fsdp_devices, batch_size=64,
        checkpoint_base_dir=str(checkpoint_root), resume=False,
        # Legacy trainer tests loop index before saving; index3999 is update4000.
        # save_schedule below names/filters checkpoints by actual update count.
        save_interval=1000 if stage == 's1' else 3999, keep_period=1000,
        num_train_steps=1000 if stage == 's1' else 9000)


def install_save_schedule(trainer, stage):
    wanted = {1000} if stage == 's1' else {4000, 9000}
    original = trainer._checkpoints.save_state

    def save(manager, train_state, data_loader, loop_step):
        # The same actual-step convention is used by both arms. 1000+4000=5000.
        update_count = int(train_state.step)
        if update_count in wanted:
            return original(manager, train_state, data_loader, update_count)
        return None

    trainer._checkpoints.save_state = save
    return trainer


def data_environment(manifest):
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ['EAE_STEPS_DIR'] = manifest['steps_dir']
    os.environ['EAE_LOWDIM'] = manifest['lowdim']


def install_progress_write_throttle():
    """Keep every finite check; reduce only ordinary progress fsync frequency.

    Process-local to these two new arms. Existing trainers and frozen source are
    unchanged. Ten divides smoke50/S1/main lengths, so final progress is saved.
    """
    import leaf_guard
    if getattr(leaf_guard.atomic, '_scale_progress_throttled', False):
        return
    original = leaf_guard.atomic

    def atomic(path, record):
        step = record.get('step')
        if (Path(path).name == 'STEP.json' and record.get('finite') is True
                and isinstance(step, int) and step > 3 and step % 10):
            return
        return original(path, record)

    atomic._scale_progress_throttled = True
    leaf_guard.atomic = atomic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=list(NAMES), required=True)
    p.add_argument('--stage', choices=['s1', 'main'], default='s1')
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--fsdp-devices', type=int, choices=[4, 8], default=8)
    p.add_argument('--checkpoint-root', type=Path)
    p.add_argument('--smoke-steps', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    hold = HERE/'TRAINING_HOLD.json'
    if a.mode == 'train' and hold.exists() and json.loads(hold.read_text()).get('status') == 'WAIT_USER_DECISION':
        raise RuntimeError('Expanded training waits for explicit user decision after P/C/S results: '+str(hold))
    manifest = json.loads(a.manifest.read_text())
    h20_bound = None
    if socket.gethostname().startswith('dsw-'):
        # Reuse the already running H20 pilots' physical data/source binding.
        # Only paths change; model, schedule, mixture, seed and budget do not.
        global _NATIVE
        pilot = ROOT/'training/small_pilots_20261105'
        sys.path.insert(0, str(pilot))
        import h20_launch as h20_bootstrap
        h20_bound = h20_bootstrap.bindings()
        _, _NATIVE = h20_bootstrap.bootstrap(h20_bound)
        if a.checkpoint_root is None:
            a.checkpoint_root = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints')
        manifest = dict(manifest, steps_dir=h20_bound['steps_dir'], lowdim=h20_bound['lowdim'])
    cfg = configure(a.arm, a.stage, fsdp_devices=a.fsdp_devices,
                    checkpoint_root=a.checkpoint_root)
    if h20_bound is not None:
        cfg = dataclasses.replace(cfg, assets_base_dir=h20_bound['assets'])
    cfg = dataclasses.replace(cfg, resume=a.resume)
    if a.mode == 'train':
        if socket.gethostname() not in {
            'deepx-a100-40g-1', 'deepx-a100-40g-2', 'deepx-a100-40g-3',
            'dsw-256308-895bf55d5-cv7pl', 'dsw-256309-594799c9bb-hrf9t',
            'dsw-256310-866b558db4-kvnfm', 'dsw-256313-7c5577578f-l44qk',
        }:
            raise ValueError('Scale-up training requires an authorized A100/H20 node')
        # Missing files cannot be trained; this is not an extra research gate.
        ready_path = Path(manifest['cf_demos'])/'DATA_READY.json'
        if not ready_path.exists():
            raise FileNotFoundError('Expanded data still pending: '+str(ready_path))
        ready = json.loads(ready_path.read_text())
        if ready.get('status') != 'READY' or Path(ready['cf_path']) != Path(manifest['cf_demos']):
            raise ValueError('Expanded data readiness receipt does not match requested pack')
        if abs(ready['motion_pair_sampling_fraction_target'] - 8845/82800) > 1e-12:
            raise ValueError('CF internal motion mixture differs from the matched recipe')
        for field in ['cf_demos', 'steps_dir', 'lowdim']:
            if not Path(manifest[field]).exists():
                raise FileNotFoundError(manifest[field])
        if not Path(cfg.weight_loader.params_path).exists():
            raise FileNotFoundError(cfg.weight_loader.params_path)
    native = native_launcher()
    if a.mode == 'train':
        install_progress_write_throttle()
    os.environ['CRAFT_PROGRESS_PATH'] = str(HERE/'runtime/metrics'/
        (a.arm+'_'+a.stage+('_smoke'+str(a.smoke_steps) if a.smoke_steps else ''))/'STEP.json')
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
        return install_save_schedule(trainer, a.stage) if name == 'train' and not a.smoke_steps else trainer
    native.eae_config.import_script = import_script
    native.install_observation_adapter()
    native.install_data_adapter()
    from scale_data import install as install_scale_data
    install_scale_data()
    data_environment(manifest)
    args = ['--mode', a.mode, '--variant', 'check', '--stage', 'B',
            '--exp-name', cfg.exp_name, '--cf-demos', manifest['cf_demos'],
            '--cf-fraction', str(manifest['cf_fraction'])]
    if a.smoke_steps:
        args += ['--smoke-steps', str(a.smoke_steps)]
    return native.eae_config.main(args)


if __name__ == '__main__':
    main()
