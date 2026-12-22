"""Inspect or run the approved relation CF continuation from expanded_bn/9000."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
NAME = 'relation_cf_20261124_s42'
PACK = HERE / 'pack'
SOURCE = E / 'training/supplement_20261119/launch.py'


def verify_relation_pack():
    stamp = PACK / 'DATA_READY.json'
    if not stamp.exists():
        return None
    r = json.loads(stamp.read_text())
    if (r['status'] != 'PASS' or r['verified'] is not True or r['attempted_scenes'] != 150
            or r['positive_pairs'] < 120 or r['frames'] < 20000 or r['verified_prefix_pairs'] < 10
            or r['data_id'] != 'stack_relation_cf_20261124'
            or hashlib.sha256((PACK / 'segments.json').read_bytes()).hexdigest() != r['segments_sha256']):
        raise ValueError(f'Invalid relation gate or changed pack at {stamp}')
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('inspect', 'run'))
    parser.add_argument('--run-dir', type=Path, default=HERE/'runs/relation_s42')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('matched_wrist_recipe', SOURCE)
    wrist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrist)
    cfg = dataclasses.replace(wrist.configure('ctrl_s42', 8), exp_name=NAME)
    manifest, old_hash = wrist.data_binding()
    r = verify_relation_pack()
    data_info = (E.parent/'20261019_pi05_control_confirmation/official_data/lerobot'
                 / manifest['standard_dataset'] / 'meta/info.json')
    standard = json.loads(data_info.read_text())['total_frames']
    all_indices = round(standard / .75)
    relation = (all_indices - standard) // 2
    if (cfg.batch_size, cfg.seed, cfg.num_train_steps, cfg.model.craft_fm_only) != (64, 42, 3000, True):
        raise ValueError('Unexpected control recipe')
    if not (wrist.SOURCE / '_METADATA').is_file():
        raise FileNotFoundError(wrist.SOURCE)
    config = dict(name=NAME, source=str(wrist.SOURCE), checkpoint_dir=str(cfg.checkpoint_dir),
                  updates=cfg.num_train_steps, seed=cfg.seed, devices=cfg.fsdp_devices,
                  batch_size=cfg.batch_size, lr=repr(cfg.lr_schedule), optimizer=repr(cfg.optimizer),
                  interface=cfg.model.scale_interface, fm_only=cfg.model.craft_fm_only,
                  old_cf=manifest['cf_demos'], old_receipt_sha256=old_hash, relation_cf=str(PACK),
                  fractions=dict(standard=.75, expanded_cf=.125, relation_cf=.125),
                  epoch_indices=dict(total=all_indices, standard=standard, relation_cf=relation,
                                     expanded_cf=all_indices-standard-relation),
                  relation_caption_share_within_relation_pack=(r['relation_step_frames']/r['frames'] if r else None),
                  data_gate=r if r else 'WAIT_DATA')
    if args.mode == 'inspect':
        print(json.dumps(config, indent=2))
        return
    if not r:
        raise RuntimeError('WAIT_DATA: relation pack has not passed its registered gates')
    import jax
    if jax.default_backend() != 'gpu' or jax.local_device_count() != 8:
        raise RuntimeError(f'Expected eight leased GPUs; received {jax.local_devices()}')
    if cfg.checkpoint_dir.exists():
        raise FileExistsError(f'Checkpoint directory already exists: {cfg.checkpoint_dir}')
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'CONFIG.json').open('x') as f:
        print(json.dumps(config, indent=2), file=f)
    os.environ['CRAFT_PROGRESS_PATH'] = str(run_dir/'STEP.json')
    native = wrist.scale.native_launcher()
    original_build = native.eae_config.build_config

    def build(**kwargs):
        original, _ = original_build(**kwargs)
        from openpi.training import config as registry
        registry._CONFIGS_DICT[native.eae_config.CONFIG_NAME] = cfg
        return original, cfg

    native.eae_config.build_config = build
    native.install_observation_adapter()
    native.install_data_adapter()
    extra_py = [
        str(HERE),
        str(E / 'training/scaleup_20261104'),
        str(E / 'training/dependencies'),
        str(E / 'code/pi05/src'),
        str(E / 'code/pi05/packages/openpi-client/src'),
    ]
    existing_py = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
    os.environ['PYTHONPATH'] = os.pathsep.join(extra_py + [p for p in existing_py if p not in extra_py])
    from train_data import RelationCFMix
    from openpi.training import data_loader
    data_loader.CfDemoDataset = RelationCFMix
    wrist.scale.install_progress_write_throttle()
    wrist.scale.data_environment(manifest)
    native.eae_config.main(['--mode', 'train', '--variant', 'check', '--stage', 'B', '--exp-name', NAME,
                            '--cf-demos', manifest['cf_demos'], '--cf-fraction', '.25'])
    last = json.loads((run_dir/'STEP.json').read_text())
    ck = cfg.checkpoint_dir/'3000'
    if last['step'] != 3000 or not last['finite'] or not (ck/'params/_METADATA').is_file():
        raise RuntimeError(f'Training did not finish at finite update 3000: {last}')
    tmp = run_dir/'FINISHED.pending'
    tmp.write_text(json.dumps(dict(status='PASS', arm=NAME, steps=3000, checkpoint=str(ck)))+'\n')
    tmp.replace(run_dir/'FINISHED.json')


if __name__ == '__main__':
    main()
