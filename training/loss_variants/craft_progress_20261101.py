"""Durable actual-step metrics, independent of delayed/NUL stdout on NFS."""
import datetime
import functools
import json
import os
from pathlib import Path
import jax
import numpy as np

def install(trainer):
    path=Path(os.environ['CRAFT_PROGRESS_PATH'])
    base=trainer.jax
    target=trainer.train_step
    class Proxy:
        def __getattr__(self,name):return getattr(base,name)
        def jit(self,fn,*args,**kwargs):
            compiled=base.jit(fn,*args,**kwargs)
            if not (isinstance(fn,functools.partial) and fn.func is target):return compiled
            def actual_step(*args,**kwargs):
                state,info=compiled(*args,**kwargs)
                metrics={k:float(v) for k,v in jax.device_get(info).items()}
                finite=all(np.isfinite(v) for v in metrics.values())
                step=int(jax.device_get(state.step))
                record=dict(step=step,finite=finite,metrics=metrics,
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                if finite:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    temporary=path.with_name(path.name+'.pending')
                    temporary.write_text(json.dumps(record,indent=2)+'\n')
                    temporary.replace(path)
                else:
                    failure=path.with_name('NONFINITE_STEP_'+str(step)+'.json')
                    failure.write_text(json.dumps(record,indent=2)+'\n')
                    raise FloatingPointError('Nonfinite CRAFT training metrics at step '+str(step))
                return state,info
            return actual_step
    trainer.jax=Proxy()
    return trainer
