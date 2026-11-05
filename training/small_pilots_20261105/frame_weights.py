"""Increase sampling weight at branch-relevant anchors; never remove frames.

The state pack stores the 14 executed qpos coordinates, with action[t] equal to
state[t+1]. For same-start, different-caption sibling trajectories find the
first executed target differing by >0.02 in any of those 14 coordinates. Give
anchors whose length-H action chunk contains that target weight 2 (others 1).
Each anchor keeps its own observation and demonstrated action; later branch
states are NOT treated as identical states or substituted for each other.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CF = ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'


def frame_plan(segments, state, *, horizon=50, threshold=.02, start_atol=1e-5, seed=42):
    if state.ndim != 2 or state.shape[1] < 14:
        raise ValueError('Need the 14 actually executed coordinates')
    real = np.asarray(state[:, :14])
    if not np.isfinite(real).all():
        raise ValueError('Non-finite demonstrated state')
    windows = np.zeros(len(real), bool)
    groups = defaultdict(list)
    for i, s in enumerate(segments):
        groups[s['group']].append(i)
    rows, rejected_start, no_divergence = [], 0, 0
    for ids in groups.values():
        for i in ids:
            a = segments[i]
            candidates = []
            for j in ids:
                if i == j or a['caption'] == segments[j]['caption']:
                    continue
                b = segments[j]
                if not np.allclose(real[a['lo']], real[b['lo']], rtol=0, atol=start_atol):
                    rejected_start += 1
                    continue
                n = min(a['hi']-a['lo'], b['hi']-b['lo'])-1
                if n <= 0:
                    continue
                # Difference is measured in action targets, not padded32D.
                diff = np.max(np.abs(real[a['lo']+1:a['lo']+1+n] -
                                     real[b['lo']+1:b['lo']+1+n]), axis=-1)
                crossed = np.flatnonzero(diff > threshold)
                if len(crossed):
                    candidates.append(int(crossed[0]))
                else:
                    no_divergence += 1
            if not candidates:
                continue
            d = min(candidates)
            lo, hi = max(0, d-horizon+1), min(d+1, a['hi']-a['lo'])
            windows[a['lo']+lo:a['lo']+hi] = True
            rows.append(dict(segment=i, group=a['group'], kind=a.get('kind'),
                             divergence_action_index=d, anchor_start=lo, anchor_end=hi))
    # One copy of EVERY frame plus one extra copy of marked frames. A fixed
    # shuffle prevents outer MixtureDataset modulo tails preferring early tasks.
    frames = np.concatenate([np.arange(len(real), dtype=np.int64), np.flatnonzero(windows)])
    np.random.default_rng(seed).shuffle(frames)
    counts = np.bincount(frames, minlength=len(real))
    assert np.all(counts == 1+windows.astype(np.int64))
    by_kind = Counter()
    for s in segments:
        by_kind[s.get('kind', 'unknown')] += int(windows[s['lo']:s['hi']].sum())
    stats = dict(raw_frames=len(real), weighted_frame_slots=len(frames),
                 boosted_frames=int(windows.sum()), boosted_segments=len(rows),
                 weight_inside=2, weight_outside=1, cf_fraction=.25,
                 executed_dimensions=14, horizon=horizon, threshold=threshold,
                 start_atol=start_atol, rejected_start_pairs=rejected_start,
                 no_divergence_pairs=no_divergence, boosted_by_kind=dict(by_kind),
                 all_frames_retained=True, gap_deleted=0, windows=rows)
    return frames, stats


def prepare(path=CF):
    path = Path(path)
    segments = json.loads((path/'segments.json').read_text())
    state = np.load(path/'state.npy', mmap_mode='r')
    frames, stats = frame_plan(segments, state)
    stats.update(cf_demos=str(path), segment_sha256=hashlib.sha256((path/'segments.json').read_bytes()).hexdigest(),
                 state_shape=list(state.shape), status='PREPARED_CPU_ONLY', gpu_started=False)
    np.save(HERE/'weighted_frames.npy', frames)
    (HERE/'FRAME_WEIGHT_PLAN.json').write_text(json.dumps(stats, indent=2)+'\n')
    return stats


def install():
    from openpi.training import data_loader as dl
    native = dl.CfDemoDataset
    class WeightedCFDataset(native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self._episode_range is not None:
                raise ValueError('This pilot uses the full unchanged small CF pack')
            self._frames, self.weight_plan = frame_plan(self._segments, self._state, horizon=self._horizon)
    dl.CfDemoDataset = WeightedCFDataset


if __name__ == '__main__':
    stats = prepare()
    print(json.dumps({k:v for k,v in stats.items() if k != 'windows'}, indent=2))
