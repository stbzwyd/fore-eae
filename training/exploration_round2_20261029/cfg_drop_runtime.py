"""Opt-in 10% instruction dropout; unchanged native parameter tree/inference."""
import dataclasses
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi import transforms
from openpi.models import model as base
from openpi.models import pi0


@dataclasses.dataclass(frozen=True)
class DropTokenizePrompt(transforms.TokenizePrompt):
    probability:float=.1
    seed:int=42
    _generators:dict=dataclasses.field(default_factory=dict,init=False,repr=False,compare=False)

    def __call__(self,data):
        # StepCheck's separate counterfactual-token conversion has no actions;
        # leave it unchanged. Only the current, already-selected main prompt drops.
        if 'actions' in data:
            from torch.utils.data import get_worker_info
            worker=get_worker_info();worker_seed=int(worker.seed) if worker is not None else 0
            key=(os.getpid(),worker.id if worker is not None else -1)
            if key not in self._generators:
                self._generators[key]=np.random.default_rng(np.random.SeedSequence(
                    [self.seed+291029,worker_seed&0xffffffff,worker_seed>>32]))
            if self._generators[key].random()<self.probability:data=dict(data,prompt='')
        # Native tokenizer sees the exact normalized, unpadded state (including
        # its original dtype), before JAX's float32 conversion. No state re-binning.
        return super().__call__(data)


class DropLoader:
    def __init__(self, original, seed, trace_dir):
        self.original=original;self.count=0
        transform=next(t for t in original.data_config().model_transforms.inputs
                       if isinstance(t,transforms.TokenizePrompt))
        if not transform.discrete_state_input:raise ValueError('Native Pi05 state tokenization required')
        self.tokenizer=transform.tokenizer
        self.null_header=self.tokenizer.tokenize('',np.zeros(14))[0][:6]
        self.trace=Path(trace_dir)/'cfg_drop_batches.jsonl'
        self.trace.parent.mkdir(parents=True,exist_ok=True)

    def data_config(self):return self.original.data_config()

    def __iter__(self):
        for observation,actions in self.original:
            ids=np.asarray(observation.tokenized_prompt)
            mask=np.asarray(observation.tokenized_prompt_mask)
            dropped=np.all(ids[:,:len(self.null_header)]==self.null_header[None,:],axis=-1)&np.all(mask[:,:6],axis=-1)
            def place(x,like):
                sharding=like.sharding
                if isinstance(sharding,jax.sharding.NamedSharding):
                    sharding=jax.sharding.NamedSharding(sharding.mesh,
                        jax.sharding.PartitionSpec(*sharding.spec[:np.ndim(x)]))
                return jax.make_array_from_process_local_data(sharding,x)
            drop_array=place(dropped,observation.tokenized_prompt_mask)
            with self.trace.open('a') as out:
                out.write(json.dumps(dict(batch=self.count,n=len(ids),dropped=np.flatnonzero(dropped).tolist()))+'\n')
            self.count+=1
            yield dict(main=(observation,actions),dropped=drop_array)


def loss_and_metrics(model,rng,observation,actions,dropped,*,train=False):
    """Native check/FM forward; check auxiliary is masked only on null rows."""
    if model.fs_offsets or model.ck_pc_w or model.ck_counterfactual_prompt:
        raise ValueError('This fixed arm uses original check auxiliaries without FS/PCC/caption-NCE')
    preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
    observation=base.preprocess_observation(preprocess_rng,observation,train=train)
    noise=jax.random.normal(noise_rng,actions.shape)
    time=jax.random.beta(time_rng,1.5,1,actions.shape[:-2])*.999+.001
    x=time[...,None,None]*noise+(1-time[...,None,None])*actions
    prefix,prefix_mask,prefix_ar=model.embed_prefix(observation)
    suffix,suffix_mask,suffix_ar,condition=model.embed_suffix(observation,x,time)
    mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
    ar=jnp.concatenate([prefix_ar,suffix_ar],axis=0)
    (_,hidden),kv=model.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(mask,ar),
        positions=jnp.cumsum(mask,axis=1)-1,adarms_cond=[None,condition])
    velocity=model.action_out_proj(hidden[:,-model.action_horizon:])
    fm=jnp.mean(jnp.square(velocity-(noise-actions)),axis=-1)
    metrics=dict(fm_loss=jnp.mean(fm),cfg_drop_fraction=jnp.mean(dropped),
                 cfg_check_aux_fraction=jnp.mean(~dropped))
    if model.ck_queries and observation.ck_labels is not None:
        length=prefix.shape[1]
        kv=jax.tree.map(lambda a:a[:,:,:length],kv)
        aux,ck=model._ck_loss(rng,observation,actions,kv,prefix,prefix_mask,prefix_ar)
        if aux.shape!=dropped.shape:raise ValueError('Check auxiliary must remain per-example for dropout masking')
        # Empty instructions cannot define the original step's completion or
        # caption/action compatibility. Keep all FM targets; skip this aux only.
        aux=jnp.where(dropped,0.,aux)
        fm=fm+aux[:,None]
        metrics.update(ck)
        metrics['cfg_masked_ck_aux']=jnp.mean(aux)
    return fm,metrics


def install(train_module,trace_dir):
    original_torch=train_module._data_loader.create_torch_data_loader
    def create_torch(data_config,**kwargs):
        group=data_config.model_transforms
        inputs=tuple(DropTokenizePrompt(t.tokenizer,t.discrete_state_input,.1,kwargs['seed'])
            if isinstance(t,transforms.TokenizePrompt) else t for t in group.inputs)
        data_config=dataclasses.replace(data_config,model_transforms=dataclasses.replace(group,inputs=inputs))
        return original_torch(data_config,**kwargs)
    train_module._data_loader.create_torch_data_loader=create_torch
    original=train_module._data_loader.create_data_loader
    def create(config,**kwargs):
        return DropLoader(original(config,**kwargs),config.seed+291029,trace_dir)
    train_module._data_loader.create_data_loader=create
    optax,nnx_utils=train_module.optax,train_module.nnx_utils
    def step(config,rng,state,batch):
        model=nnx.merge(state.model_def,state.params);model.train()
        def objective(policy):
            obs,actions=batch['main']
            losses,metrics=loss_and_metrics(policy,jax.random.fold_in(rng,state.step),obs,actions,batch['dropped'],train=True)
            return jnp.mean(losses),metrics
        (loss,metrics),grads=nnx.value_and_grad(objective,argnums=nnx.DiffState(0,config.trainable_filter),has_aux=True)(model)
        params=state.params.filter(config.trainable_filter)
        updates,optstate=state.tx.update(grads,state.opt_state,params)
        nnx.update(model,optax.apply_updates(params,updates));updated_params=nnx.state(model)
        result=dataclasses.replace(state,step=state.step+1,params=updated_params,opt_state=optstate)
        if state.ema_decay is not None:
            result=dataclasses.replace(result,ema_params=jax.tree.map(lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,updated_params))
        kernels=nnx.state(model,nnx.All(nnx.Param,nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),lambda _,x:x.value.ndim>1))
        return result,dict(loss=loss,grad_norm=optax.global_norm(grads),param_norm=optax.global_norm(kernels),**metrics)
    train_module.train_step=step
