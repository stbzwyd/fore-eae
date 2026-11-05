"""Spawn-pickleable ModA dataset types; sampling mathematics is unchanged."""
import numpy as np
from openpi.training.data_loader import CfDemoDataset as NativeCfDemoDataset
from craft_data_20261031 import CraftDataset
from moda_data import frame_plan, draw_frame

class ModACfDataset(NativeCfDemoDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._episode_range is not None:
            raise ValueError('ModA uses the whole unchanged CF pack')
        self._branch_frames, self._other_frames, self.moda_stats = frame_plan(self._segments, self._state)
        # Keep native identity map/length. Sampling support is the complete
        # pack; unlike a truncated finite repetition index no tail is lost.
        assert np.array_equal(self._frames, np.arange(len(self._state)))

    def __getitem__(self, index):
        # PyTorch seeds NumPy in each worker from its seed42 generator.
        # Use that stream, preserving repeatable primary-frame draws.
        frame = getattr(self, '_reference_frame', None)
        if frame is None:
            frame = draw_frame(self._branch_frames, self._other_frames, np.random)
        return super().__getitem__(frame)


class ModAStepDataset(CraftDataset):
    def _frame(self, rec, frame):
        if rec['source'] != 'cf':
            return super()._frame(rec, frame)
        extra = self._raw._extra
        previous = getattr(extra, '_reference_frame', None)
        extra._reference_frame = int(frame)
        try:
            return super()._frame(rec, frame)
        finally:
            extra._reference_frame = previous
