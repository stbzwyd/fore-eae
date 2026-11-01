"""Separately compiled loss gradients; one unchanged optimizer/EMA update.

Separating executable lifetimes prevents XLA from reserving the temporary
buffers of all CRAFT branches inside one training-step allocation.
"""
import dataclasses
import functools
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
from craft_serial_grad_20261101 import METRICS
from openpi.shared import nnx_utils

def term(config,model_def,index,params,observation,actions,rng):
    model=nnx.merge(model_def,params);model.train()
    weights=(1.,config.model.craft_beta,config.model.craft_gamma,config.model.craft_gamma)
    def objective(m):
        _,metrics=m.compute_loss_and_metrics(rng,observation,actions,train=True)
        owned=[index] if index!=1 else [1,*range(4,len(METRICS))]
        values=jnp.stack([metrics[name] if i in owned else jnp.array(0.,jnp.float32)
                          for i,name in enumerate(METRICS)])
        return weights[index]*metrics[METRICS[index]],values
    (loss,metrics),grads=nnx.value_and_grad(objective,
        argnums=nnx.DiffState(0,config.trainable_filter),has_aux=True)(model)
    return grads,loss,metrics

def accumulated_term(config,model_def,index,params,observation,actions,rng,accumulated):
    grads,loss,metrics=term(config,model_def,index,params,observation,actions,rng)
    return jax.tree.map(jnp.add,accumulated,grads),loss,metrics

def update(config,state,grads,loss,values):
    params=state.params.filter(config.trainable_filter)
    updates,opt_state=state.tx.update(grads,state.opt_state,params)
    new_params=optax.apply_updates(params,updates)
    model=nnx.merge(state.model_def,state.params);model.train();nnx.update(model,new_params)
    new_params=nnx.state(model)
    state=dataclasses.replace(state,step=state.step+1,params=new_params,opt_state=opt_state)
    if state.ema_decay is not None:
        state=dataclasses.replace(state,ema_params=jax.tree.map(
            lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,new_params))
    kernels=nnx.state(model,nnx.All(nnx.Param,
        nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
        lambda _,x:x.value.ndim>1))
    return state,dict(loss=loss,grad_norm=optax.global_norm(grads),
        param_norm=optax.global_norm(kernels),**dict(zip(METRICS,values)))

def release(tree):
    """Release our completed device buffers, accounting for shared leaves."""
    seen=set()
    for x in jax.tree.leaves(tree):
        if isinstance(x,jax.Array) and id(x) not in seen:
            seen.add(id(x))
            if not x.is_deleted():x.delete()

class SingleGpuStep:
    """Single-GPU smoke with host Adam/EMA states and full GPU gradients.

    The production eight-card run uses FSDP and keeps its optimizer on GPU.
    This is state offloading, not freezing parameters or changing the batch.
    """
    def __init__(self,config,gpu=None):
        self.config=config
        self.gpu=gpu or jax.devices('gpu')[0]
        self.cpu=jax.devices('cpu')[0]
        self.first=None
        self.apply=jax.jit(functools.partial(update,config),device=self.cpu,donate_argnums=(0,1))

    def __call__(self,rng,state,batch):
        if self.first is None:
            self.first=jax.jit(functools.partial(term,self.config,state.model_def,0),device=self.gpu)
            self.rest=[jax.jit(functools.partial(accumulated_term,self.config,state.model_def,i),
                              device=self.gpu,donate_argnums=(4,)) for i in range(1,4)]
        if next(iter(jax.tree.leaves(state.params))).devices()!={self.cpu}:
            original=state
            state=jax.device_put(state,self.cpu)
            jax.block_until_ready(state)
            release(original)
        params=jax.device_put(state.params,self.gpu)
        train_rng=jax.random.fold_in(jax.device_put(rng,self.gpu),int(state.step))
        obs,actions=batch
        grads,total,values=self.first(params,obs,actions,train_rng)
        # Synchronization bounds the lifetime of each executable's temporaries.
        jax.block_until_ready(grads)
        for f in self.rest:
            grads,loss,metrics=f(params,obs,actions,train_rng,grads)
            jax.block_until_ready(grads)
            total=total+loss;values=values+metrics
        host_grads=jax.device_put(grads,self.cpu)
        host_total=jax.device_put(total,self.cpu)
        host_values=jax.device_put(values,self.cpu)
        jax.block_until_ready((host_grads,host_total,host_values))
        release((params,grads,total,values))
        return self.apply(state,host_grads,host_total,host_values)

def install(trainer):
    """Intercept ONLY this module's training-step JIT, leaving train.py intact."""
    original_step=trainer.train_step
    class JaxProxy:
        def __getattr__(self,name):return getattr(jax,name)
        def jit(self,fn,*args,**kwargs):
            if isinstance(fn,functools.partial) and fn.func is original_step:
                cfg=fn.args[0]
                if cfg.batch_size!=8 or jax.device_count()!=1:
                    raise ValueError('Host optimizer is scoped to the full batch8 single-GPU smoke')
                return SingleGpuStep(cfg)
            return jax.jit(fn,*args,**kwargs)
    trainer.jax=JaxProxy()
    return trainer
