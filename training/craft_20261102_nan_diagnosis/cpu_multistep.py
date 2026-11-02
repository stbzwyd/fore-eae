"""CPU-only multi-update audit; does not alter the frozen production sources."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys
import dataclasses
import json
import traceback
import datetime

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training/craft_20261101_objective_fix'))
import objective_fixture
from objective_fixture import audit
from audit_memory import jax,jnp,nnx,np,launch
from craft_staged_train_20261101 import term,accumulated_term,update
from openpi.training import optimizer,utils

def finite_leaves(tree):
    failures=[]
    for key,x in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a=np.asarray(x)
        if np.issubdtype(a.dtype,np.inexact) and not np.isfinite(a).all():
            failures.append(dict(path=jax.tree_util.keystr(key),dtype=str(a.dtype),shape=list(a.shape),
                nan=int(np.isnan(a).sum()),inf=int(np.isinf(a).sum())))
    return failures

def run(steps=20):
    cfg,old,new,obs,actions,og,op,ng,params=audit.fixture()
    config=dataclasses.replace(launch.configure('full'),model=cfg)
    tx=optimizer.create_optimizer(config.optimizer,config.lr_schedule,None)
    initial=[np.asarray(x).copy() for x in jax.tree.leaves(params)]
    param_dtypes=sorted({str(x.dtype) for x in initial})
    assert initial and sum(x.size for x in initial)>0
    state=utils.TrainState(step=jnp.array(0),params=params,model_def=ng,tx=tx,
        opt_state=tx.init(params.filter(config.trainable_filter)),ema_decay=.99,ema_params=jax.tree.map(lambda x:jnp.array(x,copy=True),params))
    first=jax.jit(lambda p,o,a,k:term(config,ng,0,p,o,a,k))
    rest=[jax.jit(lambda p,o,a,k,g,i=i:accumulated_term(config,ng,i,p,o,a,k,g),donate_argnums=(4,)) for i in range(1,4)]
    apply=jax.jit(lambda st,g,l,v:update(config,st,g,l,v),donate_argnums=(0,1))
    rows=[]
    for i in range(steps):
        # Some samples have no valid reference or no step support. These are
        # legal observed edge cases and must not turn the optimizer state NaN.
        current=obs
        if i%4==1:current=obs.replace(craft_ref_valid=jnp.array([0.,1.]))
        if i%4==2:current=obs.replace(craft_anchor_tmask=jnp.array([[0.,0.,0.],[1.,0.,0.]]))
        if i%4==3:current=obs.replace(craft_valid=jnp.array([0.,0.]),craft_neg_valid=jnp.zeros((2,3)))
        failures={k:finite_leaves(v) for k,v in [('pre_params',state.params),('pre_opt',state.opt_state)]}
        counts={k:len(jax.tree.leaves(v)) for k,v in [('pre_params',state.params),('pre_opt',state.opt_state)]}
        key=jax.random.fold_in(jax.random.key(42),state.step)
        grads,total,values=first(state.params,current,actions,key)
        jax.block_until_ready(grads)
        for f in rest:
            grads,l,v=f(state.params,current,actions,key,grads)
            jax.block_until_ready(grads);total=total+l;values=values+v
        failures['grad']=finite_leaves(grads)
        counts['grad']=len(jax.tree.leaves(grads))
        state,metrics=apply(state,grads,total,values)
        jax.block_until_ready(state)
        failures.update(post_params=finite_leaves(state.params),post_opt=finite_leaves(state.opt_state),ema=finite_leaves(state.ema_params))
        counts.update(post_params=len(jax.tree.leaves(state.params)),post_opt=len(jax.tree.leaves(state.opt_state)),ema=len(jax.tree.leaves(state.ema_params)))
        assert all(n>0 for n in counts.values())
        current_values=[np.asarray(x) for x in jax.tree.leaves(state.params)]
        delta=max(float(np.max(np.abs(x.astype(float)-y.astype(float)))) for x,y in zip(current_values,initial,strict=True))
        opt_counts={jax.tree_util.keystr(p):int(np.asarray(v)) for p,v in jax.tree_util.tree_flatten_with_path(state.opt_state)[0] if jax.tree_util.keystr(p).endswith('.count')}
        row=dict(step=i+1,failures={k:v for k,v in failures.items() if v},leaf_counts=counts,parameter_max_abs_change=delta,opt_counts=opt_counts,metrics={k:float(v) for k,v in metrics.items()})
        rows.append(row)
        print(json.dumps(row),flush=True)
        if row['failures']:break
    return dict(status='PASS' if len(rows)==steps and not any(r['failures'] for r in rows) else 'FAIL',
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        scope='CPU small actual Gemma, production AdamW/config, donated updates; not a reproduction of full-3B GPU-to-CPU memory transfers; independent EMA buffers avoid a fixture-only duplicate donation',
        param_dtypes=param_dtypes,parameter_elements=sum(x.size for x in initial),final_parameter_max_abs_change=rows[-1]['parameter_max_abs_change'])

if __name__=='__main__':
    try:result=run()
    except Exception:result=dict(status='ERROR',traceback=traceback.format_exc())
    output=HERE/'CPU_MULTISTEP_attempt3.json'
    with output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)
    raise SystemExit(result['status']!='PASS')
