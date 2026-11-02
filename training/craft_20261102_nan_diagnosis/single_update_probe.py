"""Opt-in diagnostics around the original staged CPU Adam/EMA update.

Use only for a separate <=2-step reproduction. This file changes no objective,
optimizer, donation flag, or production source. It records host-side leaf stats
before and after the exact original compiled update. Reading CPU buffers adds
synchronization, so absence of failure would not rule out a lifetime/race bug.
"""
from pathlib import Path
import datetime
import functools
import json
import os
import sys

import jax
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import craft_staged_train_20261101 as staged

def describe(tree):
    result=[]
    for path,value in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a=np.asarray(value)
        valid=np.isfinite(a)
        failed=not bool(valid.all())
        row=dict(path=jax.tree_util.keystr(path),dtype=str(a.dtype),shape=list(a.shape),finite=not failed)
        if a.size:
            row.update(min=float(np.min(a)),max=float(np.max(a)))
        if failed:
            row.update(nan_count=int(np.isnan(a).sum()),inf_count=int(np.isinf(a).sum()),
                first_bad_flat_indices=np.flatnonzero(~valid.reshape(-1))[:8].tolist())
        result.append(row)
    return result

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

class ProbedSingleGpuStep(staged.SingleGpuStep):
    def __init__(self,config,gpu=None):
        super().__init__(config,gpu)
        original=self.apply
        directory=Path(os.environ['CRAFT_SINGLE_UPDATE_PROBE_DIR'])
        def apply(state,grads,loss,values):
            step=int(jax.device_get(state.step))+1
            if step>2:
                raise RuntimeError('Diagnostic scope is at most two updates')
            for leaf in jax.tree.leaves((state.params,state.opt_state,grads)):
                if isinstance(leaf,jax.Array) and any(d.platform!='cpu' for d in leaf.devices()):
                    raise RuntimeError('Single-update probe must not silently download full GPU state')
            pre={name:describe(tree) for name,tree in [('params',state.params),('grads',grads),
                ('opt_state',state.opt_state),('ema',state.ema_params)]}
            record=dict(step=step,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                stage='BEFORE_UPDATE',pre=pre)
            atomic(directory/f'UPDATE_{step}.json',record)
            if any(not r['finite'] for rows in pre.values() for r in rows):
                raise FloatingPointError('Nonfinite input leaf before CPU update; see UPDATE_'+str(step)+'.json')
            new,metrics=original(state,grads,loss,values)
            jax.block_until_ready((new,metrics))
            post={name:describe(tree) for name,tree in [('params',new.params),('opt_state',new.opt_state),('ema',new.ema_params)]}
            record.update(stage='AFTER_UPDATE',post=post,metrics={k:float(v) for k,v in metrics.items()},
                all_post_leaves_finite=all(r['finite'] for rows in post.values() for r in rows))
            atomic(directory/f'UPDATE_{step}.json',record)
            if not record['all_post_leaves_finite']:
                first=next((name,r['path']) for name,rows in post.items() for r in rows if not r['finite'])
                raise FloatingPointError('First bad post-CPU-update leaf: '+str(first))
            return new,metrics
        self.apply=apply

def install(trainer):
    original_step=trainer.train_step
    class Proxy:
        def __getattr__(self,name):return getattr(jax,name)
        def jit(self,fn,*args,**kwargs):
            if isinstance(fn,functools.partial) and fn.func is original_step:
                cfg=fn.args[0]
                if cfg.batch_size!=8 or jax.device_count()!=1:
                    raise ValueError('Probe requires the unchanged batch8 single GPU path')
                return ProbedSingleGpuStep(cfg)
            return jax.jit(fn,*args,**kwargs)
    trainer.jax=Proxy()
    return trainer
