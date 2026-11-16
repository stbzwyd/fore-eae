"""New model identities and episode subsets under exact historical x100 contract."""
import json
import os
from pathlib import Path
from protocol import BASE, E, H, W, atomic, read, resolve, sha

FORE = next(p for p in E.parents if p.name == 'fore')
OLD = FORE / 'v2/runs/20261010_v14_benchmarks/evaluation/20261013_padding20'
RUN = E
REPO_ID = 'fore/robotwin2_clean50x50_official_pi05'
MODE = 'PI05_HISTORICAL50_NEW_NOISE_REPEAT'
JOB = read(os.environ['FORE_REUSE50_JOB'])
HERE = Path(JOB['runtime'])
CHECKPOINT = Path(JOB['checkpoint'])
PORT = JOB['port']


def contract():
    return read(JOB['historical_contract'])


def selections(stage):
    assert stage == 'all'
    rows = contract()['panels'][JOB['task']]['scenes']
    return [dict(task=JOB['task'], **rows[ep]) for ep in JOB['episodes']]


def source_check():
    cfg = contract()
    assert sha(JOB['historical_contract']) == JOB['historical_contract_sha256']
    assert (cfg['action_horizon'], cfg['execute_steps'], cfg['denoise_steps']) == (50, 50, 10)
    assert cfg['noise_contract'] == 'np.default_rng(SeedSequence([42,scene_seed,original_episode_index,call])).standard_normal((50,32)).astype(float32)'
    assert JOB['noise_contract'] == 'numpy_seedsequence_42_scene_episode_call_replicate_v1' and JOB['replicate']==1
    panel = cfg['panels'][JOB['task']]
    assert sha(panel['path']) == panel['sha256']
    assert [dict(episode=i, **x) for i, x in enumerate(read(panel['path'])['accepted'])] == panel['scenes']
    assert JOB['episodes'] == list(range(100)) and JOB['stage']=='repeat100'
    return read(HERE / 'official_launcher_ready.json')


def identity(scene, registration):
    return dict(scene, mode=MODE, checkpoint=str(CHECKPOINT), step=JOB['step'], total_optimizer_updates=JOB['total_optimizer_updates'], replicate=JOB['replicate'],
        protocol='clean', horizon=50, execute_steps=50, denoise_steps=10, model=JOB['model'],
        interface=JOB['interface'], registration_sha256=JOB['immutable_descriptor_sha256'],
        norm_stats_sha256=registration['norm_stats_sha256'],
        scene_panel_sha256=contract()['panels'][scene['task']]['sha256'],
        policy_source='official_openpi_jax_ema_with_registered_scale_interface',
        training_action_parameterization='arm_delta_gripper_absolute', policy_output='absolute14_native_output_transforms',
        custom_padding_constraint=False, smoothing=False, noise_contract=JOB['noise_contract'],
        historical_baseline_batch=str(BASE), comparison_scope='user_selected_negative_tasks_one_new_noise_repeat',
        actual_host=JOB['host'])


def episode_dir(scene):
    return Path(JOB['out']) / 'episodes' / scene['task'] / f"episode{scene['episode']:03d}"


def existing(scene, registration, verify_hashes=False):
    row = resolve(JOB, scene)
    if row is not None:
        assert row['norm_stats_sha256'] == registration['norm_stats_sha256']
    return row
