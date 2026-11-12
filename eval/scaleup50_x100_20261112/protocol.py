"""Exact historical execute50 contract and immutable per-scene reuse."""
import hashlib
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/scaleup50_x100_20261112'
OLD = E / 'validation/scaleup50_reuse_20261110'
BASE = E.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100'
AUTH = 'user-complete-50x100-select-cases-20261112'
MODELS = ('B0', 'expanded_plain', 'expanded_bn')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Preserve frozen file: {path}'
    else:
        atomic(path, value)


def result_path(descriptor, episode):
    return Path(descriptor['out']) / 'episodes' / descriptor['task'] / f'episode{episode:03d}' / 'result.json'


def resolve(descriptor, scene):
    """One row per task/episode/model. Old complete first20 is the sole authority."""
    episode = scene['episode']
    new = result_path(descriptor, episode)
    reused = False
    source = new
    if episode < 20:
        old = Path(descriptor['reuse_first20']['out']) / 'episodes' / descriptor['task'] / f'episode{episode:03d}' / 'result.json'
        old_row = read(old)
        if old_row.get('complete'):
            assert not new.exists(), f'Duplicate completed old/new scene: {old}'
            source, reused = old, True
    row = read(source)
    if not row.get('complete'):
        return None
    assert row['task'] == descriptor['task'] and row['episode'] == episode
    assert row['seed'] == scene['seed'] and row['language'] == scene['language']
    assert row['checkpoint'] == descriptor['checkpoint']
    assert (row['horizon'], row['execute_steps'], row['denoise_steps']) == (50, 50, 10)
    assert row['noise_contract'] == 'numpy_seedsequence_42_scene_episode_call_v1'
    assert row['interface'] == descriptor['interface'] and row['model'] == descriptor['model']
    expected = descriptor['reuse_first20']['descriptor_sha256'] if reused else descriptor['immutable_descriptor_sha256']
    assert row['registration_sha256'] == expected, f'Descriptor mismatch: {source}'
    return dict(task=row['task'], episode=episode, seed=row['seed'], language=row['language'],
                success=bool(row['success']), steps=row['steps'], path=str(source),
                result_sha256=sha(source), reused_first20=reused,
                actual_host=row.get('actual_host'), execute_steps=50,
                video=str(source.parent / 'evaluation.mp4'),
                norm_stats_sha256=row['norm_stats_sha256'])


def summarize(descriptor):
    summary_path = Path(descriptor['out']) / 'summary.json'
    cached = read(summary_path)
    if (cached.get('complete') and cached.get('descriptor_sha256') == descriptor['immutable_descriptor_sha256']
            and cached.get('expected') == len(descriptor['episodes'])):
        return cached
    contract = read(descriptor['historical_contract'])
    rows = []
    for episode in descriptor['episodes']:
        scene = contract['panels'][descriptor['task']]['scenes'][episode]
        row = resolve(descriptor, scene)
        if row is not None:
            rows.append(row)
    expected = len(descriptor['episodes'])
    value = dict(complete=len(rows) == expected, valid_complete=len(rows) == expected,
                 episodes=len(rows), expected=expected, successes=sum(r['success'] for r in rows),
                 rows=rows, model=descriptor['model'], task=descriptor['task'],
                 stage=descriptor['stage'], execute_steps=50, denoise_steps=10,
                 reused_episodes=sum(r['reused_first20'] for r in rows),
                 descriptor_sha256=descriptor['immutable_descriptor_sha256'],
                 scope='Historical exact50x100; first20 exploratory, final80 confirmation; no scene filtering')
    atomic(summary_path, value)
    return value


def immutable_descriptor(job):
    path = W / 'descriptors' / (job['name'] + '.json')
    descriptor = read(path)
    descriptor['immutable_descriptor_sha256'] = sha(path)
    return descriptor
