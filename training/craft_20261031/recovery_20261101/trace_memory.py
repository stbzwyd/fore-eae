"""CPU-only shape trace of the failed 3B batch8 graph; no weights or GPU use."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
import json
from pathlib import Path
import sys
import math
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import launch
import jax
import jax.numpy as jnp
import flax.nnx as nnx

def main():
    cfg=launch.configure('full',smoke=20)
    print('Trace actual3B constructor, batch8 full loss and gradient; CPU shapes only',flush=True)
    abstract=nnx.eval_shape(cfg.model.create,jax.random.key(0))
    graph,params=nnx.split(abstract)
    obs,actions=cfg.model.inputs_spec(batch_size=8)
    def objective(parameters,observation,target):
        model=nnx.merge(graph,parameters);model.train()
        loss,_=model.compute_loss_and_metrics(jax.random.key(42),observation,target,train=True)
        return jnp.mean(loss)
    closed=jax.make_jaxpr(jax.value_and_grad(objective))(params,obs,actions)
    records=[];seen=set();equations=0
    def nested(value,path):
        if hasattr(value,'jaxpr'):walk(value.jaxpr,path)
        elif hasattr(value,'eqns'):walk(value,path)
        elif isinstance(value,dict):
            for k,v in value.items():nested(v,path+'/'+str(k))
        elif isinstance(value,(list,tuple)):
            for i,v in enumerate(value):nested(v,path+'/'+str(i))
    def walk(jaxpr,path):
        nonlocal equations
        if id(jaxpr) in seen:return
        seen.add(id(jaxpr))
        for i,eq in enumerate(jaxpr.eqns):
            equations+=1;where=path+'/'+str(i)+':'+str(eq.primitive)
            for v in eq.outvars:
                a=getattr(v,'aval',None)
                if a is not None and hasattr(a,'shape') and hasattr(a,'dtype'):
                    size=math.prod(a.shape)*a.dtype.itemsize
                    if size>=64*1024**2:records.append(dict(path=where,shape=list(a.shape),dtype=str(a.dtype),bytes=size))
            nested(eq.params,where)
    walk(closed.jaxpr,'gradient')
    records.sort(key=lambda v:v['bytes'],reverse=True)
    result=dict(status='TRACED',batch=8,aux_samples=8,equations=equations,
        largest_buffers=records[:150],large_buffers=len(records),
        note='Jaxpr shapes are diagnostic; not a GPU peak-memory estimate or a passed smoke test.')
    target=Path(__file__).with_name('MEMORY_SHAPES.json')
    with target.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status='TRACED',equations=equations,largest=records[:8])),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        with Path(__file__).with_name('TRACE_FAILURE.txt').open('x') as f:f.write(error)
        raise
