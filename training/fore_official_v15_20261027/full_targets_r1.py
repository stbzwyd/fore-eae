"""Native full-data target wrapper; only replace standardized target loading.

Inherited __getitem__, transforms, main sampler and episode-boundary masks are
unchanged. All FM examples remain, including the final16 frames of each episode.
"""
from pathlib import Path
import numpy as np
from openpi.training.data_loader import ForesightTargetDataset as NativeTargets


class RawDelta16TargetDataset(NativeTargets):
    def _load(self):
        if not np.array_equal(self._offsets, np.asarray([16], np.int64)):
            raise ValueError('This full-data variant uses fixed future16 only')
        root = Path(self._features_dir)
        self._features = np.load(root/'features.npy', mmap_mode='r')
        self._episode_end = np.load(root/'episode_end.npy', mmap_mode='r')
        if (self._features.shape != (549787, 3, 2048) or
                self._episode_end.shape != (549787,)):
            raise ValueError('Use the complete originalbase feature/end cache')
        self._mean = np.zeros((1, 3, 2048), np.float32)
        self._std = np.ones((1, 3, 2048), np.float32)


def install():
    from openpi.training import data_loader
    data_loader.ForesightTargetDataset = RawDelta16TargetDataset
