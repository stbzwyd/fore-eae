"""Observe returned smoke batches without drawing RNG or changing any sample.

Only enabled by the new-root launcher with EAE_SMOKE_AUDIT_DIR. The original
batch sampler is iterated once; prefetch indices are queued in the parent and
committed only after the matching DataLoader.__next__ successfully returns.
This proves loaded/returned batches. Training step receipts separately bind the
first N returned batches to N successful updates in the unmodified train loop.
"""
from collections import Counter, deque
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mixture(dataset):
    seen=set()
    while id(dataset) not in seen:
        seen.add(id(dataset))
        if all(hasattr(dataset,k) for k in ('_base','_extra','_len')):
            return dataset
        if not hasattr(dataset,'_dataset'):
            return None
        dataset=dataset._dataset
    raise RuntimeError('Dataset wrapper cycle')


class _Trace:
    def __init__(self, dataset, directory):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.mixture=dataset;self.extra=dataset._extra
        for name in ('_frames','_seg_of','_segments','_path'):
            if not hasattr(self.extra,name):raise RuntimeError('Unknown CF index contract: '+name)
        self.base_len=len(dataset._base);self.extra_len=len(self.extra)
        self.pending=deque();self.sequence=0;self.epoch=-1
        self.file=(self.directory/'consumed.jsonl').open('x',buffering=1)
        doc=dict(protocol='motion_smoke_returned_batches_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 audit_sha256=_sha(__file__),base_frames=self.base_len,cf_frames=self.extra_len,
                 mixture_length=len(dataset),cf_path=str(self.extra._path),
                 cf_segments_sha256=_sha(Path(self.extra._path)/'segments.json'),
                 mapping='i < base_len: base[i]; otherwise extra[(i-base_len)%cf_frames]',
                 commit='after successful torch DataLoader.__next__; first N batches require N successful training steps',
                 rng_calls_added=0,sampler_unchanged=True)
        with (self.directory/'observer.json').open('x') as f:json.dump(doc,f,indent=2);f.write('\n')

    def commit(self):
        if not self.pending:raise RuntimeError('Returned batch has no observed sampler indices')
        epoch,indices=self.pending.popleft();branches=Counter();kinds=Counter();motion=Counter()
        for i in indices:
            if i<0 or i>=len(self.mixture):raise RuntimeError('Observed index outside dataset')
            if i<self.base_len:branches['base']+=1;continue
            branches['cf']+=1
            local=(i-self.base_len)%self.extra_len
            frame=int(self.extra._frames[local]);segment=self.extra._segments[int(self.extra._seg_of[frame])]
            kind=str(segment.get('kind','unknown'));kinds[kind]+=1
            variant=segment.get('variant')
            if kind=='motion' or variant=='motion_true':
                motion['push' if variant=='motion_alternative' else 'grasp' if variant=='motion_true' else str(variant or 'unknown')]+=1
        row=dict(batch_index=self.sequence,epoch=epoch,monotonic_ns=time.monotonic_ns(),time_ns=time.time_ns(),indices=indices,batch_size=len(indices),
                 branch_counts={'base':branches['base'],'cf':branches['cf']},
                 cf_kind_counts=dict(kinds),motion_kind_counts=dict(motion))
        self.file.write(json.dumps(row,separators=(',',':'))+'\n');self.file.flush();os.fsync(self.file.fileno())
        self.sequence+=1


class _Sampler:
    def __init__(self, original, trace):self.original=original;self.trace=trace
    def __len__(self):return len(self.original)
    def __iter__(self):
        for batch in self.original:
            # Copy for provenance only. Yield the original object unchanged.
            self.trace.pending.append((self.trace.epoch,[int(i) for i in batch]))
            yield batch


class _ReturnedIterator:
    def __init__(self, original, trace):self.original=original;self.trace=trace
    def __iter__(self):return self
    def __next__(self):
        batch=next(self.original)
        self.trace.commit()
        return batch


def install(directory):
    """Install once in the parent, before the training DataLoader is built."""
    import torch.utils.data
    cls=torch.utils.data.DataLoader
    if getattr(cls,'_motion_smoke_audit_installed',False):raise RuntimeError('Smoke observer already installed')
    original_init=cls.__init__;original_iter=cls.__iter__
    owner={'trace':None}
    def init(loader,*args,**kwargs):
        original_init(loader,*args,**kwargs)
        mixed=_mixture(loader.dataset)
        if mixed is None:return
        if owner['trace'] is not None:raise RuntimeError('Smoke requires exactly one mixed training DataLoader')
        if getattr(loader,'in_order',True) is not True:raise RuntimeError('Out-of-order loader cannot bind sampler indices')
        trace=_Trace(mixed,directory);owner['trace']=trace
        object.__setattr__(loader,'_motion_smoke_trace',trace)
        object.__setattr__(loader,'batch_sampler',_Sampler(loader.batch_sampler,trace))
    def iterate(loader):
        trace=getattr(loader,'_motion_smoke_trace',None)
        if trace is None:return original_iter(loader)
        # Epoch rollover follows the unmodified loader. Abandoned prefetched
        # batches never become consumed receipts.
        trace.pending.clear();trace.epoch+=1
        return _ReturnedIterator(original_iter(loader),trace)
    cls.__init__=init;cls.__iter__=iterate;cls._motion_smoke_audit_installed=True
    def restore():
        cls.__init__=original_init;cls.__iter__=original_iter
        del cls._motion_smoke_audit_installed
        if owner['trace'] is not None:owner['trace'].file.close()
    return restore
