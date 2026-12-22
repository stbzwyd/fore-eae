"""Equally interleave the registered expanded CF stream and the new same-scene pairs."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
E = TRAINING.parent
SCALE = TRAINING / 'scaleup_20261104'
for _p in (
    str(E / 'code/pi05/src'),
    str(E / 'code/pi05/packages/openpi-client/src'),
    str(TRAINING / 'dependencies'),
    str(SCALE),
    str(HERE),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scale_data

PACK = HERE / 'pack'


class RelationCfDemoDataset(scale_data.NATIVE_CF):
    """Top-level picklable subclass of native CfDemoDataset so spawn workers unpickle cleanly."""


class RelationCFMix:
    def __init__(self, expanded_path, *args, **kwargs):
        self.old = scale_data.ScaleCfDemoDataset(expanded_path, *args, **kwargs)
        self.relation = RelationCfDemoDataset(str(PACK), *args, **kwargs)
        self.relation._frames = np.random.default_rng(42).permutation(self.relation._frames)
        # The native CRAFT reader also indexes CF reference frames by a global ID.
        offset = len(self.old._state)
        self._segments = list(self.old._segments) + [
            dict(s, lo=s['lo'] + offset, hi=s['hi'] + offset) for s in self.relation._segments]
        n = np.arange(max(len(self.old), len(self.relation)), dtype=np.int64)
        self._frames = np.empty(2 * len(n), dtype=np.int64)
        self._frames[::2] = self.old._frames[n % len(self.old)]
        self._frames[1::2] = offset + self.relation._frames[n % len(self.relation)]

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, index):
        i = index.__index__()
        stream = self.relation if i % 2 else self.old
        return stream[(i // 2) % len(stream)]
