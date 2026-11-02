"""Nonempty-leaf and deliberate NaN localization checks for the host probe."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
import flax.nnx as nnx
import jax,jax.numpy as jnp
import optax
from single_update_probe import describe

model=nnx.Linear(3,2,rngs=nnx.Rngs(42));params=nnx.state(model)
rows=describe(params)
assert len(rows)==2 and all(r['finite'] for r in rows)
assert sum(int(jnp.prod(jnp.array(r['shape']))) for r in rows)==8
bad=jax.tree.map(lambda x:x.at[0,1].set(jnp.nan) if x.ndim==2 else x,params)
bad_rows=describe(bad);fail=[r for r in bad_rows if not r['finite']]
assert len(fail)==1 and fail[0]['path']=="['kernel'].value" and fail[0]['nan_count']==1
tx=optax.adamw(1e-4);opt=tx.init(params);optr=describe(opt)
assert len(optr)>=5 and all(r['finite'] for r in optr)
result=dict(status='PASS',params_leaf_count=len(rows),params_elements=8,optimizer_leaf_count=len(optr),
    params=rows,injected_failure=fail[0],optimizer_paths=[r['path'] for r in optr])
with (HERE/'PROBE_CONTRACT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result),flush=True)
