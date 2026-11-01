"""Allocation analysis for separately compiled CRAFT backward components."""
import os
import sys
from pathlib import Path
import argparse
import dataclasses
import functools
import json
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import craft_queue

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=1);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    locks=craft_queue.acquire([a.gpu])
    if not locks:raise RuntimeError('Occupied GPU')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
    import launch
    import jax
    import jaxtyping
    import flax.nnx as nnx
    from craft_memory_20261101 import CraftMemoryConfig
    from craft_staged_train_20261101 import term,accumulated_term
    from openpi.training import sharding
    jax.config.update('jax_compilation_cache_dir',str(Path('/home/yandong.wang/.cache/jax')))
    cfg=launch.configure('full',smoke=20)
    cfg=dataclasses.replace(cfg,model=CraftMemoryConfig(**dataclasses.asdict(cfg.model)))
    model=nnx.eval_shape(cfg.model.create,jax.random.key(0))
    graph,params=nnx.split(model)
    obs,actions=cfg.model.inputs_spec(batch_size=8)
    result=[]
    jaxtyping.config.update('jaxtyping_disable',True)
    for index in range(4):
        print('COMPILING TERM',index,flush=True);start=time.monotonic()
        if index==0:
            f=jax.jit(functools.partial(term,cfg,graph,index),device=jax.devices()[0])
            arguments=(params,obs,actions,jax.random.key(42))
        else:
            f=jax.jit(functools.partial(accumulated_term,cfg,graph,index),device=jax.devices()[0],donate_argnums=(4,))
            arguments=(params,obs,actions,jax.random.key(42),params.filter(cfg.trainable_filter))
        with sharding.set_mesh(sharding.make_mesh(1)):
            compiled=f.lower(*arguments).compile()
        m=compiled.memory_analysis()
        fields={k:getattr(m,k) for k in dir(m) if k.endswith('_size_in_bytes')}
        size=fields['argument_size_in_bytes']+fields['output_size_in_bytes']-fields['alias_size_in_bytes']+fields['temp_size_in_bytes']
        item=dict(term=index,compile_s=time.monotonic()-start,memory=fields,total_GiB=size/1024**3)
        result.append(item);print(json.dumps(item),flush=True)
        with out.with_name(out.stem+f'_term{index}.json').open('x') as file:json.dump(item,file,indent=2)
        del compiled
    with out.open('x') as f:json.dump(dict(status='COMPILED',components=result),f,indent=2)

if __name__=='__main__':main()
