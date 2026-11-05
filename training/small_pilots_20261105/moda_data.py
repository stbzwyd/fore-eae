"""ModA: sample cmdchan branch windows with probability 1/3 inside CF.

The frozen cmdchan window is [segment.lo, segment.lo + clip(first divergence,
4, 16)). We reuse that definition, but keep every other frame, including the
old GAP. No cross-trajectory observation is substituted. Standard/CF mixing
remains the existing 75/25 MixtureDataset.
"""
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MIN_W, MAX_W, THRESH, BRANCH_SHARE = 4, 16, .02, 1 / 3


def branch_windows(segments, state):
    """Exact frozen cmdchan window rule, over real14D qpos in this pack."""
    if state.ndim != 2 or state.shape[1] != 14:
        raise ValueError('Expected actual14D qpos, not padded policy actions')
    groups = defaultdict(list)
    for i, segment in enumerate(segments):
        groups[segment['group']].append(i)
    windows = {}
    for ids in groups.values():
        for i in ids:
            others = [j for j in ids if j != i]
            if not others:
                continue
            divergences = []
            a = segments[i]
            for j in others:
                b = segments[j]
                n = min(a['hi'] - a['lo'], b['hi'] - b['lo'])
                diff = np.abs(state[a['lo']:a['lo']+n] - state[b['lo']:b['lo']+n]).max(axis=-1)
                crossed = np.flatnonzero(diff > THRESH)
                divergences.append(int(crossed[0]) if len(crossed) else n)
            windows[i] = int(np.clip(min(divergences), MIN_W, MAX_W))
    return windows


def frame_plan(segments, state):
    windows = branch_windows(segments, state)
    mask = np.zeros(len(state), dtype=bool)
    kinds = Counter()
    for i, width in windows.items():
        segment = segments[i]
        end = min(segment['lo'] + width, segment['hi'])
        mask[segment['lo']:end] = True
        kinds[segment.get('kind', 'unknown')] += end - segment['lo']
    branch, other = np.flatnonzero(mask), np.flatnonzero(~mask)
    if not len(branch) or not len(other):
        raise ValueError('ModA requires both window and non-window frames')
    assert len(branch) + len(other) == len(state)
    stats = dict(branch_segments=len(windows), branch_frames=len(branch),
                 other_frames=len(other), raw_frames=len(state), branch_share=BRANCH_SHARE,
                 cf_fraction=.25, gap_deleted=0, all_frames_have_positive_probability=True,
                 executed_dimensions=14, threshold=THRESH, window_min=MIN_W, window_max=MAX_W,
                 branch_frames_by_kind=dict(kinds),
                 window_hist=dict(Counter(windows.values())))
    return branch, other, stats


def draw_frame(branch, other, rng):
    pool = branch if rng.random() < BRANCH_SHARE else other
    randint = getattr(rng, 'integers', None) or rng.randint
    return int(pool[randint(len(pool))])


def install():
    from openpi.training import data_loader as dl
    from moda_spawn_data import ModACfDataset, ModAStepDataset
    dl.CfDemoDataset = ModACfDataset
    dl.StepCheckDataset = ModAStepDataset


def prepare(cf):
    cf = Path(cf)
    segments = json.loads((cf/'segments.json').read_text())
    state = np.load(cf/'state.npy', mmap_mode='r')
    branch, other, stats = frame_plan(segments, state)
    stats.update(cf_demos=str(cf), segment_sha256=hashlib.sha256((cf/'segments.json').read_bytes()).hexdigest(),
                 state_shape=list(state.shape), source_rule='training/cmdchan_20261103/cmdchan_data.py branch_windows')
    return branch, other, stats
