"""Verify all gradients and one Adam/EMA update against the native train step, all using the NEW repaired objective."""
from pathlib import Path
import json
import sys
import traceback
import dataclasses
import objective_fixture
from objective_fixture import audit
from audit_memory import jax,jnp,nnx,np,launch,maxdiff
from craft_staged_train_20261101 import term,accumulated_term,update
from openpi.training import optimizer,utils

def run():
    cfg,old,new,obs,actions,og,op,ng,np_ = audit.fixture()
    config=dataclasses.replace(launch.configure('full'),model=cfg)
    trainer=launch.eae_config.import_script('train')
    tx=optimizer.create_optimizer(config.optimizer,config.lr_schedule,weight_decay_mask=None)
    # Nonzero step gives a nonzero warmup LR and exercises an actual update.
    trainable=np_.filter(config.trainable_filter)
    opt_state=tx.init(trainable)
    zero_grad=jax.tree.map(jnp.zeros_like,trainable)
    for _ in range(3):
        _,opt_state=tx.update(zero_grad,opt_state,trainable)
    state=utils.TrainState(step=jnp.array(3),params=np_,model_def=ng,tx=tx,
        opt_state=opt_state,ema_decay=.99,ema_params=np_)
    rng=jax.random.key(42)
    print('Compare separate gradient executables and a single Adam/EMA update to native',flush=True)
    native=jax.jit(lambda key,st,batch:trainer.train_step(config,key,st,batch))(rng,state,(obs,actions))
    key=jax.random.fold_in(rng,state.step)
    g,total,values=jax.jit(lambda p,o,a,k:term(config,ng,0,p,o,a,k))(np_,obs,actions,key)
    for i in range(1,4):
        f=jax.jit(lambda p,o,a,k,g,i=i:accumulated_term(config,ng,i,p,o,a,k,g))
        g,loss,metrics=f(np_,obs,actions,key,g)
        total=total+loss;values=values+metrics
    serial=jax.jit(lambda st,g,l,v:update(config,st,g,l,v))(state,g,total,values)
    for a,b in zip(jax.tree.leaves(native),jax.tree.leaves(serial),strict=True):
        np.testing.assert_allclose(a,b,atol=2e-5,rtol=2e-4)
    assert int(serial[0].step)==4
    parameter_change=maxdiff(serial[0].params,state.params)
    assert parameter_change>0
    return dict(status='PASS',same_parameters_rng_data_noise_time=True,
        one_adam_update=True,one_ema_update=True,next_step=int(serial[0].step),
        parameter_change=parameter_change,parameter_max_abs_diff=maxdiff(native[0].params,serial[0].params),
        optimizer_max_abs_diff=maxdiff(native[0].opt_state,serial[0].opt_state),
        ema_max_abs_diff=maxdiff(native[0].ema_params,serial[0].ema_params),
        metrics_max_abs_diff=maxdiff(native[1],serial[1]))

if __name__=='__main__':
    try:r=run()
    except Exception:r=dict(status='FAIL',traceback=traceback.format_exc())
    print(json.dumps(r),flush=True)
    with Path(sys.argv[1]).open('x') as f:json.dump(r,f,indent=2)
    raise SystemExit(r['status']!='PASS')
