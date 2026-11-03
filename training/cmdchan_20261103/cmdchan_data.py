"""cmdchan training data: branch-window CF frames (fit) and preserve frames (delta -> 0).

Same raw items and transforms as the FM42 recipe. Only the CF frame list and a per-sample
weight `cmdchan_w` change. LeRobot base frames carry no weight key, so they become preserve frames.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from openpi.training import data_loader as dl

NativeCfDemoDataset = dl.CfDemoDataset
NativeStepCheckDataset = dl.StepCheckDataset

# Window W = clip(first diverging frame, MIN_W, MAX_W). Preserve frames start GAP after it.
MIN_W, MAX_W, GAP, THRESH = 4, 16, 8, .02
BRANCH_SHARE = 2/3  # of the CF part: 50% branch, 25% CF preserve given --cf-fraction .75


def diverge_frame(state, a, b, thresh=THRESH):
    n = min(a['hi']-a['lo'], b['hi']-b['lo'])
    diff = np.abs(state[a['lo']:a['lo']+n]-state[b['lo']:b['lo']+n]).max(axis=-1)
    over = np.flatnonzero(diff > thresh)
    return int(over[0]) if len(over) else n


def branch_windows(segments, state):
    """segment index -> W for segments that have a same-start sibling; others are absent."""
    groups = defaultdict(list)
    for i, s in enumerate(segments):
        groups[s['group']].append(i)
    windows = {}
    for ids in groups.values():
        for i in ids:
            others = [j for j in ids if j != i]
            if others:
                d = min(diverge_frame(state, segments[i], segments[j]) for j in others)
                windows[i] = int(np.clip(d, MIN_W, MAX_W))
    return windows


def frame_plan(segments, state):
    """(branch frames, preserve frames, stats) over global CF pack frame indices."""
    windows = branch_windows(segments, state)
    branch, keep = [], []
    for i, s in enumerate(segments):
        w = windows.get(i)
        if w is not None:
            branch.append(np.arange(s['lo'], min(s['lo']+w, s['hi']), dtype=np.int64))
        start = s['lo']+(w if w is not None else 0)+GAP
        if start < s['hi']:
            keep.append(np.arange(start, s['hi'], dtype=np.int64))
    branch, keep = np.concatenate(branch), np.concatenate(keep)
    kinds = defaultdict(int)
    for i in windows:
        kinds[segments[i]['kind']] += windows[i]
    stats = dict(branch_segments=len(windows), branch_frames=int(len(branch)), preserve_frames=int(len(keep)),
                 branch_frames_by_kind=dict(kinds),
                 window_hist={int(k): int(v) for k, v in zip(*np.unique(list(windows.values()), return_counts=True))})
    return branch, keep, stats


class BranchCfDataset(NativeCfDemoDataset):
    def __init__(self, path, action_horizon, done_within, gripper_dims, **kwargs):
        super().__init__(path, action_horizon, done_within, gripper_dims, **kwargs)
        if self._episode_range is not None:
            raise ValueError('cmdchan uses the whole CF pack; unset EAE_CF_EPISODES')
        branch, keep, self.plan_stats = frame_plan(self._segments, self._state)
        self._is_branch = np.zeros(len(self._state), bool)
        self._is_branch[branch] = True
        repeat = max(1, int(round(BRANCH_SHARE/(1-BRANCH_SHARE)*len(keep)/len(branch))))
        self._frames = np.concatenate([np.tile(branch, repeat), keep])
        self.plan_stats.update(branch_repeat=repeat, cf_items=int(len(self._frames)),
                               branch_share=float(repeat*len(branch)/len(self._frames)))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item['cmdchan_w'] = np.float32(self._is_branch[int(self._frames[index.__index__()])])
        return item


class _Capture:
    """Retain exactly the raw item consumed by StepCheckDataset."""
    def __init__(self, dataset):
        self.dataset, self.last = dataset, None

    def __getitem__(self, index):
        self.last = self.dataset[index]
        return self.last

    def __len__(self):
        return len(self.dataset)


class CmdChanStepCheckDataset(NativeStepCheckDataset):
    def __init__(self, dataset, transforms, model_config, steps_dir, lowdim):
        super().__init__(_Capture(dataset), transforms, model_config, steps_dir, lowdim)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        # The repack transform drops unknown keys; base LeRobot frames have none -> preserve.
        result['cmdchan_w'] = np.float32(self._dataset.last.get('cmdchan_w', 0.))
        return result


def install_data_adapter():
    dl.CfDemoDataset = BranchCfDataset
    dl.StepCheckDataset = CmdChanStepCheckDataset
