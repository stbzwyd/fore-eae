"""Opt-in auxiliary positive-pair training; original model/loader files unchanged."""
import dataclasses
import json
import os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

from common_input_fm import prepare_pair_inputs, endpoint_loss
from policy_endpoint import assert_shared_inputs, coupled_observations, predict_velocity


def auxiliary_loss(model, batch, rng, *, mode, train=True):
    observation_a,actions_a,observation_b,actions_b,valid_horizon=batch
    prep_rng,noise_rng,time_rng,anchor_rng=jax.random.split(rng,4)
    a,b=coupled_observations(observation_a,observation_b,prep_rng,train=train)
    noise=jax.random.normal(noise_rng,actions_a.shape)
    time=jax.random.beta(time_rng,1.5,1,actions_a.shape[:1])*.999+.001
    anchor=jax.random.bernoulli(anchor_rng,.5,actions_a.shape[:1]).astype(jnp.int32)
    inputs=prepare_pair_inputs(actions_a,actions_b,noise,time,anchor=anchor,
        valid_horizon_mask=valid_horizon,real_dims=14,mode=mode,min_time=.5,max_overlap_sq=4.)
    va=predict_velocity(model,a,inputs.noisy_a,time)
    vb=predict_velocity(model,b,inputs.noisy_b,time)
    value,metrics=endpoint_loss(va,vb,inputs)
    return value,{'pair_'+key:val for key,val in metrics.items()}


class PairStream:
    """Deterministic pair order, original production repack/norm/tokenizer stack."""
    def __init__(self,pack,data_config,batch_size,seed,sharding,trace_dir):
        from build_same_start_pairs import SameStartPairsDataset
        from openpi import transforms
        self.dataset=SameStartPairsDataset(pack)
        if batch_size<1 or batch_size%jax.device_count():raise ValueError('Aux pair batch must be divisible by GPU count')
        self.batch_size=batch_size;self.sharding=sharding;self.rng=np.random.default_rng(seed)
        self.order=np.arange(len(self.dataset));self.cursor=len(self.order);self.epoch=-1;self.count=0
        self.transform=transforms.compose([
            *data_config.repack_transforms.inputs,*data_config.data_transforms.inputs,
            transforms.Normalize(data_config.norm_stats,use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs])
        self.trace_dir=Path(trace_dir);self.trace_dir.mkdir(parents=True,exist_ok=True)
        self.trace=(self.trace_dir/'pair_batches.jsonl').open('x',buffering=1)
    def _index(self):
        if self.cursor==len(self.order):self.rng.shuffle(self.order);self.cursor=0;self.epoch+=1
        i=int(self.order[self.cursor]);self.cursor+=1;return i
    def next(self):
        from openpi.models.model import Observation
        indices=[self._index() for _ in range(self.batch_size)];left=[];right=[];masks=[]
        for i in indices:
            a,b,mask=self.dataset.get_raw_pair(i)
            left.append(self.transform(a));right.append(self.transform(b));masks.append(mask)
        stack=lambda rows:jax.tree.map(lambda *xs:np.stack(xs),*rows)
        aa,bb=stack(left),stack(right)
        oa,ob=Observation.from_dict(aa),Observation.from_dict(bb)
        assert_shared_inputs(oa,ob)
        actions_a,actions_b=aa['actions'],bb['actions']
        if (actions_a.shape[-1]!=32 or actions_b.shape!=actions_a.shape or
            np.any(actions_a[...,14:]!=0) or np.any(actions_b[...,14:]!=0)):
            raise ValueError('Paired actions must have exactly14 real coordinates then18 zero pads')
        value=(oa,actions_a,ob,actions_b,np.stack(masks).astype(bool))
        self.trace.write(json.dumps(dict(batch_index=self.count,epoch=self.epoch,pair_indices=indices))+'\n');self.trace.flush();self.count+=1
        if self.sharding is not None:
            return jax.tree.map(lambda x:jax.make_array_from_process_local_data(self.sharding,x),value)
        return jax.tree.map(jnp.asarray,value)


class AugmentedLoader:
    def __init__(self,original,stream):self.original=original;self.stream=stream
    def data_config(self):return self.original.data_config()
    def __iter__(self):
        for main in self.original:yield {'main':main,'pair':self.stream.next()}


def install(train_module,*,pack,mode,pair_weight,pair_batch_size,trace_dir):
    """Install only on this newly loaded train module, never change old files.

    The main FM RNG is exactly the original fold_in(rng,state.step). The pair
    RNG is independently derived with a fixed fold constant. Both experimental
    modes have identical main path, pairs, augmentation/RNG and forward count.
    Pair weight0 follows the untouched original loader/train_step directly.
    """
    if mode not in ('paired','common') or pair_weight<0:raise ValueError('Invalid new loss configuration')
    if pair_weight==0:return
    original_create=train_module._data_loader.create_data_loader
    def create(config,**kwargs):
        original=original_create(config,**kwargs)
        stream=PairStream(pack,original.data_config(),pair_batch_size,config.seed+23017,
                          kwargs.get('sharding'),trace_dir)
        return AugmentedLoader(original,stream)
    train_module._data_loader.create_data_loader=create
    nnx=train_module.nnx;optax=train_module.optax;nnx_utils=train_module.nnx_utils
    def step(config,rng,state,batch):
        model=nnx.merge(state.model_def,state.params);model.train()
        def loss_fn(model,rng,main,pairs):
            observation,actions=main
            original,metrics=model.compute_loss_and_metrics(rng,observation,actions,train=True)
            aux,aux_metrics=auxiliary_loss(model,pairs,jax.random.fold_in(rng,23017),mode=mode)
            value=jnp.mean(original)+pair_weight*aux
            return value,dict(metrics,**aux_metrics,pair_aux_loss=aux,pair_aux_weight=jnp.asarray(pair_weight))
        train_rng=jax.random.fold_in(rng,state.step)
        diff_state=nnx.DiffState(0,config.trainable_filter)
        (loss,metrics),grads=nnx.value_and_grad(loss_fn,argnums=diff_state,has_aux=True)(model,train_rng,batch['main'],batch['pair'])
        params=state.params.filter(config.trainable_filter)
        updates,new_opt_state=state.tx.update(grads,state.opt_state,params)
        nnx.update(model,optax.apply_updates(params,updates));new_params=nnx.state(model)
        new_state=dataclasses.replace(state,step=state.step+1,params=new_params,opt_state=new_opt_state)
        if state.ema_decay is not None:
            new_state=dataclasses.replace(new_state,ema_params=jax.tree.map(
                lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,new_params))
        kernels=nnx.state(model,nnx.All(nnx.Param,nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),lambda _,x:x.value.ndim>1))
        return new_state,dict(loss=loss,grad_norm=optax.global_norm(grads),param_norm=optax.global_norm(kernels),**metrics)
    train_module.train_step=step
