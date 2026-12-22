"""Same native base samples; FM has no unused future I/O, AUX/FS add rawdelta16."""
from openpi.training.data_loader import TransformedDataset
from full_targets_r1 import RawDelta16TargetDataset


class NoFutureTargetDataset(TransformedDataset):
    def __init__(self, dataset, transforms, offsets, features_dir):
        super().__init__(dataset, transforms)


def install(phase):
    if phase not in ('FM', 'AUX', 'FS'):
        raise ValueError('Unknown near-v15 phase')
    from openpi.training import data_loader
    data_loader.ForesightTargetDataset = NoFutureTargetDataset if phase == 'FM' else RawDelta16TargetDataset
