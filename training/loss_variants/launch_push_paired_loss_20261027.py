"""Opt-in E2 exploration on the unchanged v2+push main-data recipe.

PLAN is stdlib-only/read-only. Both modes add identical positive-pair exposure;
paired/common isolate input coupling, whereas comparison with plain push FM
also includes the auxiliary positive exposure. No existing file is modified.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import socket
import sys

import launch_paired_loss as legacy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CF = ROOT / 'training/cf_demos/dev8_ep0_29_plus_motion_20261026'
DEFAULT_A100_CF = ROOT / 'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'
DEFAULT_PACK = ROOT / 'training/loss_variants/packs/same_start_train_20261026_v1'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('plan', 'inspect', 'train'), default='plan')
    p.add_argument('--pair-mode', choices=('paired', 'common'), required=True)
    p.add_argument('--pair-pack', type=Path, default=DEFAULT_PACK)
    p.add_argument('--pair-weight', type=float, default=.1)
    p.add_argument('--pair-batch-size', type=int, default=8)
    p.add_argument('--cf-demos', type=Path)
    p.add_argument('--data-location', choices=('auto', 'a100', 'h20'), default='auto')
    p.add_argument('--exp-name')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fsdp-devices', type=int, default=8)
    p.add_argument('--init-params', type=Path, default=ROOT.parent / '20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params')
    p.add_argument('--smoke-steps', type=int, default=0)
    a = p.parse_args(argv)
    a.exp_name = a.exp_name or f'explore_e2_{a.pair_mode}_s{a.seed}'
    if (Path(a.exp_name).name != a.exp_name or
            not a.exp_name.startswith('explore_e2_')):
        p.error('Use a fresh explore_e2_* experiment name')
    if (a.steps < 1 or a.seed < 0 or a.smoke_steps < 0 or not math.isfinite(a.pair_weight) or a.pair_weight < 0 or
            a.fsdp_devices < 1 or a.pair_batch_size < 1 or
            a.pair_batch_size % a.fsdp_devices):
        p.error('Invalid steps/seed/auxiliary batch/weight/device settings')
    if a.data_location == 'auto':
        a.data_location = 'a100' if socket.gethostname() == 'deepx-a100-40g-3' else 'h20'
    a.cf_demos = (a.cf_demos or (DEFAULT_A100_CF if a.data_location == 'a100' else DEFAULT_CF)).resolve()
    a.pair_pack = a.pair_pack.resolve()
    a.init_params = a.init_params.resolve()
    return a


def forwarded_argv(a):
    # These are actual eae_config CLI arguments; resume/overwrite are absent.
    args = ['--mode', 'inspect' if a.mode == 'plan' else a.mode, '--stage', 'B', '--variant', 'check',
            '--steps', str(a.steps), '--fsdp-devices', str(a.fsdp_devices),
            '--init-params', str(a.init_params), '--exp-name', a.exp_name,
            '--seed', str(a.seed), '--schedule', 'warmup_steps=200',
            '--schedule', 'peak_lr=1e-5', '--schedule', 'decay_steps=5000',
            '--schedule', 'decay_lr=1e-6',
            '--override', 'ck_counterfactual_prompt=false',
            '--override', 'ck_pc_w=0.0',
            '--cf-demos', str(a.cf_demos), '--cf-fraction', '.25']
    if a.smoke_steps:
        args += ['--smoke-steps', str(a.smoke_steps)]
    return args


def receipt(a):
    files = [Path(__file__), ROOT / 'training/eae_config.py',
             ROOT / 'training/eae_data_variant.py',
             ROOT / 'training/loss_variants/launch_paired_loss.py',
             ROOT / 'training/loss_variants/paired_runtime.py',
             ROOT / 'training/loss_variants/common_input_fm.py',
             ROOT / 'training/loss_variants/policy_endpoint.py']
    manifest = a.pair_pack / 'manifest.json'
    summary = a.cf_demos / 'summary.json'
    return dict(protocol='push_paired_endpoint_exploration_20261027_v1',
                created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                mode=a.mode, pair_mode=a.pair_mode, exp_name=a.exp_name,
                data_location=a.data_location,
                steps=a.steps, seed=a.seed, initialization=str(a.init_params),
                main_data='Unchanged v2+push full-frame mixture',
                cf_demos=str(a.cf_demos), cf_fraction=.25,
                cf_summary_sha256=legacy.sha(summary) if summary.is_file() else None,
                pair_pack=str(a.pair_pack),
                pair_pack_manifest_sha256=legacy.sha(manifest) if manifest.is_file() else None,
                pair_weight=a.pair_weight, pair_batch_size=a.pair_batch_size,
                main_batch_size=64, extra_positive_branches_per_update=2*a.pair_batch_size,
                exposure_note='Auxiliary pairs add positive exposure beyond plain push FM. Paired/common use identical pairs, weighting and forward count; plain push vs common does not isolate coupling.',
                paired_objective='Both modes use masked14D endpoint MSE, equal t^2 FM weighting',
                main_caption_distribution='Original check/step-caption path retained; main OS-entropy draws are not claimed bitwise matched',
                no_resume=True, overwrite=False, old_source_modified=False,
                source_sha256={str(p.relative_to(ROOT)): legacy.sha(p) for p in files},
                forwarded_argv=forwarded_argv(a))


def main(argv=None):
    a = parse_args(argv)
    launch = receipt(a)
    if a.mode == 'plan':
        print(json.dumps(dict(status='PLAN', gpu=False, network=False, writes=False,
                              inherited_cf_episode_subset='cleared before inspect/train', **launch), indent=2))
        return 0
    manifest = json.loads((a.pair_pack / 'manifest.json').read_text())
    if manifest.get('status') != 'PASS' or manifest.get('split') != 'train':
        raise ValueError('Use the verified positive-pair training pack')
    if a.mode == 'train':
        expected_host = 'deepx-a100-40g-3' if a.data_location == 'a100' else 'dsw-256310-866b558db4-kvnfm'
        if socket.gethostname() != expected_host:
            raise RuntimeError('Use the authorized A100-3 or H20-3 data binding')
        if a.data_location == 'h20':
            launch['verified_base_data'] = legacy.require_base_ready()
        else:
            base = ROOT.parent / '20261019_pi05_control_confirmation/official_data/lerobot/fore/robotwin2_clean50x50_official_pi05'
            info = base / 'meta/info.json'
            stats = json.loads(info.read_text())
            if stats.get('total_episodes') != 2500 or stats.get('total_frames') != 549787:
                raise ValueError('Original A100 base metadata differs')
            launch['verified_base_data'] = dict(path=str(base), metadata_sha256=legacy.sha(info), full_content_rehash_this_launch=False)
        for path in [a.init_params, a.cf_demos / 'images.npy', a.cf_demos / 'state.npy',
                     a.cf_demos / 'segments.json', a.cf_demos / 'summary.json']:
            if not path.exists():
                raise FileNotFoundError(path)
        if manifest.get('protocol') != 'same_start_positive_pairs_v1':
            raise ValueError('Unexpected pair training-data protocol')
        sources = manifest.get('source_datasets', {})
        if not sources:
            raise ValueError('Pair source inventory missing')
        for source in sources.values():
            for name in ('images.npy', 'state.npy', 'segments.json', 'summary.json'):
                if source.get(name, {}).get('full_sha_verified_this_build') is not True:
                    raise ValueError('Unverified pair source: ' + name)
    for name in ('EAE_CF_DEMOS', 'EAE_CF_FRACTION', 'EAE_CF_EPISODES'):
        os.environ.pop(name, None)
    if a.mode == 'inspect':
        os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
    os.environ['EAE_STEPS_DIR'] = str(ROOT / 'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM'] = str(ROOT / 'features/siglip_base_meanpool/lowdim.npz')
    sys.path.insert(0, str(ROOT / 'training'))
    import eae_config
    original_import = eae_config.import_script

    def import_variant(name):
        module = original_import(name)
        if name == 'train':
            original_main = module.main

            def actual_main(config):
                trace = legacy.write_actual_launch(config, launch)
                from paired_runtime import install
                install(module, pack=a.pair_pack, mode=a.pair_mode,
                        pair_weight=a.pair_weight, pair_batch_size=a.pair_batch_size,
                        trace_dir=trace)
                return original_main(config)

            module.main = actual_main
        return module

    eae_config.import_script = import_variant
    if a.data_location == 'a100':
        return eae_config.main(forwarded_argv(a))
    import eae_data_variant
    home = ROOT / 'training/h20_public_base_20261026/lerobot'
    cache = home.parent / 'hf_datasets_cache'
    sys.argv = [str(ROOT / 'training/eae_data_variant.py'), '--mode', a.mode,
                '--lerobot-home', str(home), '--dataset-cache', str(cache),
                '--'] + forwarded_argv(a)
    return eae_data_variant.main()


if __name__ == '__main__':
    main()
