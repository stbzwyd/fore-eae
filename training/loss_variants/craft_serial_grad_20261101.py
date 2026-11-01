"""Exact objective decomposition with serial gradient accumulation.

All four gradients use the SAME parameters, observations, augmentation RNG,
diffusion noise and time. Adam and EMA run ONCE after the sum, not per term.
No loss/batch/sample reduction or new training objective is introduced.
"""
import dataclasses
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
from openpi.shared import nnx_utils

METRICS = ('fm_loss', 'craft_skill', 'craft_change', 'craft_pres', 'craft_valid',
           'craft_aux_valid', 'craft_skill_acc', 'craft_ref_exact', 'craft_ref_arm_verb',
           'craft_neg_motion', 'craft_neg_arm', 'craft_neg_object')

def loss_and_grad(config, rng, model_def, parameters, observation, actions):
    trainable = parameters.filter(config.trainable_filter)
    diff = nnx.DiffState(0, config.trainable_filter)
    branches=[]
    weights=(1.,config.model.craft_beta,config.model.craft_gamma,config.model.craft_gamma)
    for index in range(4):
        def branch(inputs, index=index):
            params, observation, actions, rng = inputs
            model=nnx.merge(model_def,params)
            model.train()
            def objective(m):
                _, metrics=m.compute_loss_and_metrics(rng,observation,actions,train=True)
                # Only the metrics owned by this branch are returned. The other
                # forwards disappear by DCE; no gradient target is changed.
                owned=[index] if index!=1 else [1,*range(4,len(METRICS))]
                values=jnp.stack([metrics[name] if i in owned else jnp.array(0.,jnp.float32)
                                  for i,name in enumerate(METRICS)])
                return weights[index]*metrics[METRICS[index]],values
            (loss,metrics),grads=nnx.value_and_grad(objective,argnums=diff,has_aux=True)(model)
            return grads,loss,metrics
        branches.append(branch)
    def accumulate(carry,index):
        grads,loss,metrics=jax.lax.switch(index,branches,(parameters,observation,actions,rng))
        gs,total,ms=carry
        return (jax.tree.map(jnp.add,gs,grads),total+loss,ms+metrics),None
    zeros=jax.tree.map(jnp.zeros_like,trainable)
    (grads,loss,values),_=jax.lax.scan(accumulate,
        (zeros,jnp.array(0.,jnp.float32),jnp.zeros(len(METRICS),jnp.float32)),jnp.arange(4))
    return (loss,dict(zip(METRICS,values))),grads

def train_step(config,rng,state,batch):
    # S1 / FM-only control have just one loss and retain the native update.
    if config.model.craft_fm_only:
        import train
        return train._craft_native_train_step(config,rng,state,batch)
    observation,actions=batch
    train_rng=jax.random.fold_in(rng,state.step)
    (loss,metrics),grads=loss_and_grad(config,train_rng,state.model_def,state.params,observation,actions)
    params=state.params.filter(config.trainable_filter)
    updates,new_opt_state=state.tx.update(grads,state.opt_state,params)
    new_params=optax.apply_updates(params,updates)
    model=nnx.merge(state.model_def,state.params)
    model.train()
    nnx.update(model,new_params)
    new_params=nnx.state(model)
    new_state=dataclasses.replace(state,step=state.step+1,params=new_params,opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state=dataclasses.replace(new_state,ema_params=jax.tree.map(
            lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,new_params))
    kernel_params=nnx.state(model,nnx.All(nnx.Param,
        nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
        lambda _,x:x.value.ndim>1))
    return new_state,dict(loss=loss,grad_norm=optax.global_norm(grads),
                         param_norm=optax.global_norm(kernel_params),**metrics)

def install(trainer):
    if not hasattr(trainer,'_craft_native_train_step'):
        trainer._craft_native_train_step=trainer.train_step
        trainer.train_step=train_step
    return trainer
