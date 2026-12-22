"""Actual DataLoader noninterference and consumed-vs-prefetched contracts."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import motion_smoke_audit as audit


class _Base:
    def __len__(self):return 20
    def __getitem__(self,i):return np.array([i,np.random.randint(100000),random.randrange(100000)],dtype=np.int64)


class _Extra:
    def __init__(self,path):
        self._path=path;self._frames=np.arange(4);self._seg_of=np.array([0,0,1,1])
        self._segments=[dict(lo=0,hi=2,kind='true',variant='motion_true'),dict(lo=2,hi=4,kind='motion',variant='motion_alternative')]
        Path(path,'segments.json').write_text(json.dumps(self._segments))
    def __len__(self):return 4
    def __getitem__(self,i):return np.array([100+i,np.random.randint(100000),random.randrange(100000)],dtype=np.int64)


class _Mixed:
    def __init__(self,path):self._base=_Base();self._extra=_Extra(path);self._len=32
    def __len__(self):return self._len
    def __getitem__(self,i):return self._base[i] if i<len(self._base) else self._extra[(i-len(self._base))%len(self._extra)]


class _Wrapper:
    def __init__(self,dataset):self._dataset=dataset
    def __len__(self):return len(self._dataset)
    def __getitem__(self,i):return self._dataset[i]


def run_loader(path,workers,instrument=False,consume=4):
    random.seed(13);np.random.seed(27);torch.manual_seed(91)
    restore=audit.install(path/'audit') if instrument else None
    loader=None
    try:
        generator=torch.Generator().manual_seed(125)
        loader=torch.utils.data.DataLoader(_Wrapper(_Mixed(path)),batch_size=4,shuffle=True,drop_last=True,
             num_workers=workers,multiprocessing_context='spawn' if workers else None,generator=generator,
             persistent_workers=bool(workers))
        it=iter(loader);values=[next(it).numpy().tolist() for _ in range(consume)]
        states=(random.getstate(),np.random.get_state(),torch.random.get_rng_state())
        return values,states
    finally:
        if loader is not None and getattr(loader,'_iterator',None) is not None:loader._iterator._shutdown_workers()
        if restore:restore()


class Tests(unittest.TestCase):
    def check_noninterference(self,workers):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);baseline,bs=run_loader(path,workers)
            observed,os=run_loader(path,workers,True)
            self.assertEqual(baseline,observed)
            self.assertEqual(bs[0],os[0]);np.testing.assert_equal(bs[1],os[1]);self.assertTrue(torch.equal(bs[2],os[2]))
            rows=[json.loads(x) for x in (path/'audit/consumed.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),4)
            for i,row in enumerate(rows):
                self.assertEqual(row['batch_index'],i)
                self.assertEqual(sum(row['branch_counts'].values()),4)
                expected=[x if x<20 else 100+(x-20)%4 for x in row['indices']]
                self.assertEqual(expected,[x[0] for x in observed[i]])
            self.assertGreater(sum(r['motion_kind_counts'].get('push',0) for r in rows),0)
    def test_serial_samples_and_rng_unchanged(self):self.check_noninterference(0)
    def test_spawn_samples_rng_and_prefetch_unchanged(self):self.check_noninterference(2)
    def test_only_successful_returns_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);restore=audit.install(path/'audit')
            try:
                loader=torch.utils.data.DataLoader(_Mixed(path),batch_size=32,shuffle=False)
                it=iter(loader);next(it)
                with self.assertRaises(StopIteration):next(it)
                self.assertEqual(len((path/'audit/consumed.jsonl').read_text().splitlines()),1)
            finally:restore()
    def test_no_training_or_extra_rng_import_on_module_load(self):
        text=Path(audit.__file__).read_text()
        self.assertNotIn('import jax',text)
        self.assertNotIn('np.random',text)

if __name__=='__main__':unittest.main()
