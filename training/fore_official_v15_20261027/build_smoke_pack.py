"""Small real TRAIN-only pack for near-v15 wiring/optimizer smoke, not a score."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

E = Path(__file__).resolve().parents[2]
DATA = E.parent / '20261019_pi05_control_confirmation/official_data/lerobot/fore/robotwin2_clean50x50_official_pi05'
FEATURES = E / 'features/siglip_base_meanpool'
OUT = Path(__file__).resolve().parent / 'smoke_pack'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'train64_h16.npz'
    if target.exists():
        raise RuntimeError('Preserve existing smoke pack; select a new version for changes')
    low = np.load(FEATURES / 'lowdim.npz')
    features = np.load(FEATURES / 'features.npy', mmap_mode='r')
    tasks = {r['task_index']: r['task'] for r in map(json.loads, (DATA / 'meta/tasks.jsonl').read_text().splitlines())}
    eps = {r['episode_index']: r for r in map(json.loads, (DATA / 'meta/episodes.jsonl').read_text().splitlines())}
    rows, sources = [], []
    for ep in (0, 50, 100, 150, 200, 250, 300, 350):
        ids = np.flatnonzero(low['episode'] == ep)
        assert len(ids) == eps[ep]['length'] and np.all(np.diff(ids) == 1)
        frames = np.linspace(0, len(ids) - 17, 8, dtype=np.int64)
        assert len(set(frames.tolist())) == 8
        parquet = DATA / f'data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet'
        columns = pq.read_table(parquet, columns=['observation.state', 'action', 'index', 'frame_index', 'episode_index', 'task_index']).to_pydict()
        assert np.array_equal(np.asarray(columns['index']), ids)
        assert np.array_equal(np.asarray(columns['episode_index']), np.full(len(ids), ep))
        assert np.array_equal(np.asarray(columns['observation.state'], np.float32), low['state'][ids])
        assert np.array_equal(np.asarray(columns['action'], np.float32), low['action'][ids])
        sources.append(dict(path=str(parquet), sha256=sha(parquet), episode=ep, length=len(ids)))
        for frame in frames:
            i = int(ids[frame])
            future = i + 16
            assert low['episode'][future] == ep
            prompt = tasks[int(columns['task_index'][frame])]
            assert prompt.strip()
            rows.append(dict(global_indices=i, lerobot_episode=ep, frame_in_episode=int(frame),
                             state=low['state'][i], actions=low['action'][np.minimum(np.arange(i, i + 50), ids[-1])],
                             current_features=features[i], future_features=features[future], future_valid=True,
                             captions=prompt))
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(target, **arrays)
    manifest = dict(protocol='real_official_training_only_near_v15_smoke64_v1', purpose='50-update wiring/finite-loss smoke; no behavior or generalization claim',
                    data=str(DATA), selected_episodes=[r['episode'] for r in sources], rows=len(rows), future_offset_recorded_frames=16,
                    action_horizon=50, action_tail='hold last source episode action', prompt_source='original per-row task_index; no counterfactual or evaluation captions',
                    camera_order=['cam_high', 'cam_left_wrist', 'cam_right_wrist'], features_source=str(FEATURES / 'features.npy'),
                    feature_scope='frozen base SigLIP camera meanpool, not old v15 spatial 4x4 grids',
                    same_episode_all=True, parquet_lowdim_state_action_index_exact=True, files=sources,
                    metadata_sha256={str(p): sha(p) for p in [DATA / 'meta/tasks.jsonl', DATA / 'meta/episodes.jsonl', FEATURES / 'complete.json', FEATURES / 'init.json']},
                    arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k, v in arrays.items()},
                    pack=str(target), bytes=target.stat().st_size, sha256=sha(target))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(pack=str(target), bytes=target.stat().st_size, sha256=manifest['sha256'], rows=len(rows))))


if __name__ == '__main__':
    main()
