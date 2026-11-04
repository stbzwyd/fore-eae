"""Keep the original CF internal motion-pair rate without copying RGB arrays."""
import math
import numpy as np
from openpi.training import data_loader as dl

MOTION_NUMERATOR = 8845
MOTION_DENOMINATOR = 82800
NATIVE_CF = dl.CfDemoDataset


def balanced_frames(segments, *, seed=42):
    pools = [[], []]
    for s in segments:
        if 'is_motion_pair' not in s:
            raise ValueError('Expanded CF segment lacks is_motion_pair provenance')
        pools[int(bool(s['is_motion_pair']))].append(np.arange(s['lo'], s['hi'], dtype=np.int64))
    if not all(pools):
        raise ValueError('Expanded CF requires both motion-pair and arm/object segments')
    ordinary, motion = [np.concatenate(p) for p in pools]
    rng = np.random.default_rng(seed)
    rng.shuffle(ordinary); rng.shuffle(motion)
    units = math.ceil(max(len(motion)/MOTION_NUMERATOR,
                          len(ordinary)/(MOTION_DENOMINATOR-MOTION_NUMERATOR)))
    length = units*MOTION_DENOMINATOR
    i = np.arange(length, dtype=np.int64)
    # Spread each component evenly even if the outer mixture uses a partial
    # cycle; original frames are covered before repetition within a component.
    which = ((i+1)*MOTION_NUMERATOR//MOTION_DENOMINATOR >
             i*MOTION_NUMERATOR//MOTION_DENOMINATOR)
    frames = np.empty(length, np.int64)
    frames[which] = motion[np.arange(int(which.sum())) % len(motion)]
    frames[~which] = ordinary[np.arange(int((~which).sum())) % len(ordinary)]
    return frames


class ScaleCfDemoDataset(NATIVE_CF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frames = balanced_frames(self._segments)


def install():
    dl.CfDemoDataset = ScaleCfDemoDataset
