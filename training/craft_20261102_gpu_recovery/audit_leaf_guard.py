"""CPU nonzero Adam/EMA update equivalence and precise nonfinite detection."""
from pathlib import Path
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import functools
import json
import sys
import time
import traceback
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'training/loss_variants'))
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.training.utils import TrainState
from openpi.shared import array_typing as at
import craft_serial_grad_20261101 as serial
import leaf_guard


class Tiny(nnx.Module):
    def __init__(self):
        self.kernel = nnx.Param(jnp.array([[.3, -.2], [.1, .4]], jnp.float32))
        self.bias = nnx.Param(jnp.array([.05, -.1], jnp.float32))
    def compute_loss_and_metrics(self, rng, observation, actions, train=False):
        pred = observation@self.kernel.value+self.bias.value
        noise = .01*jax.random.normal(rng, pred.shape)
        fm = jnp.mean((pred-actions+noise)**2)
        skill = jnp.mean((pred+actions)**2)
        change = jnp.mean((2*pred-actions)**2)
        preserve = jnp.mean((pred-.5*actions)**2)
        metrics = {k:jnp.array(0., jnp.float32) for k in serial.METRICS}
        metrics.update(fm_loss=fm, craft_skill=skill, craft_change=change, craft_pres=preserve)
        return jnp.ones((observation.shape[0],))*(fm+.2*skill+.3*(change+preserve)), metrics


def maxdiff(a, b):
    return max(float(np.max(abs(np.asarray(x)-np.asarray(y))))
               for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True))


def run():
    model = Tiny(); graph, params = nnx.split(model)
    tx = optax.adamw(.001)
    state = TrainState(step=jnp.array(3), params=params, model_def=graph,
        tx=tx, opt_state=tx.init(params), ema_decay=.99, ema_params=params)
    config = types.SimpleNamespace(trainable_filter=nnx.Param,
        model=types.SimpleNamespace(craft_fm_only=False, craft_beta=.2, craft_gamma=.3))
    obs=jnp.array([[1.,.5],[-.1,.7]],jnp.float32)
    actions=jnp.array([[.3,.1],[.6,-.2]],jnp.float32)
    rng=jax.random.key(42); batch=(obs,actions)
    registry={}; checked=leaf_guard.make_train_step(registry)
    baseline=jax.jit(functools.partial(serial.train_step, config))(rng,state,batch)
    guarded=jax.jit(functools.partial(checked, config))(rng,state,batch)
    flags=np.asarray(guarded[1][leaf_guard.VECTOR_KEY])
    assert flags.all() and flags.ndim==1
    clean={k:v for k,v in guarded[1].items() if k!=leaf_guard.VECTOR_KEY}
    assert maxdiff(baseline[0].params,guarded[0].params)==0
    assert maxdiff(baseline[0].opt_state,guarded[0].opt_state)==0
    assert maxdiff(baseline[0].ema_params,guarded[0].ema_params)==0
    assert maxdiff(baseline[1],clean)==0
    moved=maxdiff(state.params,guarded[0].params);assert moved>0
    directory=HERE/('leaf_guard_cpu_fixture_'+str(time.time_ns()));directory.mkdir()
    path=directory/'STEP.json'
    leaf_guard.record_step(path,4,jax.device_get(guarded[1]),registry)
    assert json.loads(path.read_text())['checked_leaves']==len(flags)

    # Real NaN in an optimizer moment must report that leaf before later effects.
    opt_pairs, treedef=jax.tree_util.tree_flatten_with_path(state.opt_state)
    mu_index=next(i for i,(p,v) in enumerate(opt_pairs) if '.mu' in jax.tree_util.keystr(p))
    bad_leaves=[v for _,v in opt_pairs]
    bad_leaves[mu_index]=jnp.full_like(bad_leaves[mu_index],jnp.nan)
    bad_state=dataclasses.replace(state,opt_state=jax.tree.unflatten(treedef,bad_leaves))
    failed=jax.jit(functools.partial(checked,config))(rng,bad_state,batch)
    try:
        leaf_guard.record_step(path,5,jax.device_get(failed[1]),registry)
        raise AssertionError('Bad optimizer state was accepted')
    except FloatingPointError: pass
    failure=json.loads((directory/'NONFINITE_LEAVES_STEP_5.json').read_text())
    assert failure['first_nonfinite_leaf']['group']=='opt_state_before'
    assert '.mu' in failure['first_nonfinite_leaf']['path']
    assert json.loads(path.read_text())['step']==4

    # Exhaustive fixture groups prove path precision including gradients/updates/EMA.
    groups=[('grads', {'kernel':jnp.array([1.,jnp.inf])}),
            ('updates',{'bias':jnp.array([jnp.nan])}),
            ('params_after',{'kernel':jnp.array([0.])}),
            ('ema_after',{'bias':jnp.array([-jnp.inf])})]
    detected=jax.jit(lambda:leaf_guard.finite_vector(groups)[1])()
    np.testing.assert_array_equal(np.asarray(detected),[False,False,True,False])
    # Exercise install + JIT proxy: ordinary logging only sees scalar metrics.
    os.environ['CRAFT_PROGRESS_PATH']=str(directory/'PROXY_STEP.json')
    trainer=types.SimpleNamespace(jax=jax,train_step=serial.train_step)
    leaf_guard.install(trainer)
    updated,info=trainer.jax.jit(functools.partial(trainer.train_step,config))(rng,state,batch)
    assert leaf_guard.VECTOR_KEY not in info
    assert all(np.asarray(v).ndim==0 for v in info.values())
    assert json.loads((directory/'PROXY_STEP.json').read_text())['finite']

    # FM-only phase preserves the native trainer's objective and update.
    native=eae_config.import_script('train')
    fm=types.SimpleNamespace(trainable_filter=nnx.Param,
        model=types.SimpleNamespace(craft_fm_only=True, craft_beta=.2, craft_gamma=.3))
    fm_registry={}; fm_guard=leaf_guard.make_train_step(fm_registry)
    # This update-unit fixture deliberately uses Tiny and a compact config;
    # disable annotations only for this CPU reference call, never production.
    with at.disable_typechecking():
        a=jax.jit(functools.partial(native.train_step,fm))(rng,state,batch)
    b=jax.jit(functools.partial(fm_guard,fm))(rng,state,batch)
    assert maxdiff(a[0].params,b[0].params)==0
    assert maxdiff(a[0].opt_state,b[0].opt_state)==0
    assert maxdiff(a[0].ema_params,b[0].ema_params)==0
    return dict(status='PASS',full_actual_update_maxdiff=0,fm_only_actual_update_maxdiff=0,
        optimizer_maxdiff=0,ema_maxdiff=0,parameter_change=moved,
        checked_leaf_count=len(flags),finite_groups=list(dict.fromkeys(r['group'] for r in registry['leaves'])),
        nan_injected_optimizer_first_leaf=failure['first_nonfinite_leaf'],
        finite_last_step_preserved=True,proxy_strips_diagnostic_vector=True,
        host_transfer='only Boolean vector and ordinary scalar metrics; no full tensors',
        fixture='Tiny NNX update-only contract; reference annotation check disabled for compact CPU fixture only',
        fixture_directory=str(directory),
        scientific_improvement_claim=False)


if __name__=='__main__':
    try: result=run()
    except Exception:result=dict(status='FAIL',traceback=traceback.format_exc())
    print(json.dumps(result,indent=2),flush=True)
    with Path(sys.argv[1]).open('x') as out:json.dump(result,out,indent=2)
    raise SystemExit(result['status']!='PASS')
