"""Source-provenance guard; leaves data, transforms and training tensors unchanged."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

FLAG = '_nocf_source_is_cf'


def source_is_cf(raw):
    return 'cf_check' in raw or int(np.asarray(raw['index']).reshape(-1)[0]) < 0


from openpi.training import data_loader as dl
from craft_data_20261031 import CraftDataset

class BaseOnlyCraftDataset(CraftDataset):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        is_cf = source_is_cf(self._dataset.last)
        if is_cf:
            raise RuntimeError('R1 received a CF raw sample; training stopped')
        value[FLAG] = np.int32(0)
        return value

class AuditedTorchDataLoader(dl.TorchDataLoader):
    def __iter__(self):
        count = 0
        sample_count = 0
        cf_count = 0
        for batch in super().__iter__():
            flag = np.asarray(batch.pop(FLAG))
            count += 1
            sample_count += flag.size
            cf_count += int(flag.sum())
            if cf_count:
                raise RuntimeError('R1 consumed CF samples')
            if count <= 200 and (count == 1 or count % 10 == 0 or count == 200):
                record = dict(
                    status='PASS_ZERO_CF_FIRST_200' if count == 200 else 'OBSERVING_ZERO_CF',
                    utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    consumed_batches=count,
                    consumed_samples=sample_count,
                    cf_samples=cf_count,
                    base_samples=sample_count,
                    cf_dataset_constructed=False,
                    raw_source_checked=True,
                    scope='Actual loader batches delivered to trainer; prefetch is not counted',
                )
                path = Path(os.environ['NOCF_AUDIT_PATH'])
                tmp = path.with_suffix('.pending.json')
                tmp.write_text(json.dumps(record, indent=2) + '\n')
                tmp.replace(path)
                print('NOCF_SAMPLE_AUDIT ' + json.dumps(record), flush=True)
            yield batch



def install():
    if os.environ.get("EAE_CF_DEMOS"):
        raise RuntimeError("CF environment source must be absent")
    original = dl.create_torch_dataset

    def create(*args, **kwargs):
        if os.environ.get('EAE_CF_DEMOS'):
            raise RuntimeError('CF source appeared after configuration')
        dataset = original(*args, **kwargs)
        if isinstance(dataset, dl.MixtureDataset):
            raise RuntimeError('R1 cannot construct a CF mixture')
        return dataset

    dl.create_torch_dataset = create
    dl.StepCheckDataset = BaseOnlyCraftDataset
    dl.TorchDataLoader = AuditedTorchDataLoader
