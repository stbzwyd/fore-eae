"""E4 w=.1 unchanged, plus original-task-output retention against frozen FM42.
Only loaded into this fresh C process; frozen production/old E4 source untouched.
"""
import dataclasses, json
from pathlib import Path
from flax import struct, nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as base_model
from openpi.training.utils import TrainState
from policy_endpoint import predict_velocity
from paired_runtime import PairStream, AugmentedLoader
from swapped_preference_runtime_20261027 import auxiliary_loss

@struct.dataclass
class KeepTrainState(TrainState):
    reference_params: object = None
    teacher_params: object = None

def original_mask(observation):
    if observation.ck_labels is None:
        raise ValueError('Keep requires explicit StepCheckDataset labels, no guessed mask')
    return observation.ck_labels[...,0] == 0

def noised_main(observation, actions, rng):
    # Exact RNG order/distribution of production compute_loss_and_metrics.
    prep_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    prepared = base_model.preprocess_observation(prep_rng, observation, train=True)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2])*.999+.001
    xt = time[...,None,None]*noise+(1-time[...,None,None])*actions
    return prepared, xt, time, noise

def masked_keep(student_velocity, teacher_velocity, mask):
    error = jnp.mean(jnp.square(student_velocity[...,:14]-jax.lax.stop_gradient(teacher_velocity[...,:14])),axis=(-2,-1))
    count = jnp.sum(mask)
    # Conditional mean over eligible standard/task-prompt samples (not diluted by CF share).
    conditional = jnp.sum(jnp.where(mask,error,0.))/jnp.maximum(count,1)
    return conditional, dict(keep_loss=conditional,keep_original_fraction=jnp.mean(mask.astype(jnp.float32)),
                            keep_original_count=count,keep_batch_mean=jnp.mean(jnp.where(mask,error,0.)))

def keep_loss(policy, teacher, observation, actions, rng):
    prepared, xt, time, _ = noised_main(observation, actions, rng)
    student = predict_velocity(policy, prepared, xt, time)
    frozen = predict_velocity(teacher, prepared, xt, time)
    return masked_keep(student, frozen, original_mask(observation))

def add_references(state, shards, teacher_pure):
    expected=state.params.to_pure_dict()
    if jax.tree.structure(expected) != jax.tree.structure(teacher_pure):
        raise ValueError('FM teacher tree does not exactly match policy')
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(teacher_pure),strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'FM teacher shape/dtype mismatch: {a.shape}/{a.dtype}, {b.shape}/{b.dtype}')
    # New State containers; replace_by_pure_dict must never mutate the policy State.
    teacher = jax.tree.map(lambda x:x, state.params)
    teacher.replace_by_pure_dict(teacher_pure)
    teacher = jax.tree.map(lambda x,s:jax.device_put(x,s),teacher,shards.params)
    reference = jax.tree.map(lambda x:x.copy(),state.params)
    values={f.name:getattr(state,f.name) for f in dataclasses.fields(TrainState)}
    specs={f.name:getattr(shards,f.name) for f in dataclasses.fields(TrainState)}
    return (KeepTrainState(**values,reference_params=reference,teacher_params=teacher),
            KeepTrainState(**specs,reference_params=shards.params,teacher_params=shards.params))

def install(module, *, pack, pair_batch_size, trace_dir, teacher_path, beta=1.,
            preference_weight=.1, winner_sft_weight=.1, keep_weight=1.):
    if (beta,preference_weight,winner_sft_weight,keep_weight)!=(1.,.1,.1,1.):
        raise ValueError('C fixed coefficients must remain old E4 plus lambda_keep=1')
    original_create=module._data_loader.create_data_loader
    def create(config,**kwargs):
        original=original_create(config,**kwargs)
        return AugmentedLoader(original,PairStream(pack,original.data_config(),pair_batch_size,
                               config.seed+23017,kwargs.get('sharding'),trace_dir))
    module._data_loader.create_data_loader=create
    original_init=module.init_train_state
    def initialize(config,init_rng,mesh,*,resume):
        if resume:raise ValueError('C uses fresh B0 only')
        state,shards=original_init(config,init_rng,mesh,resume=False)
        teacher=base_model.restore_params(teacher_path,restore_type=np.ndarray)
        result=add_references(state,shards,teacher)
        with (Path(trace_dir)/'FROZEN_TEACHERS.json').open('x') as f:
            json.dump(dict(preference_reference='B0 initial policy retained unchanged',
                           keep_teacher=str(teacher_path),teacher_source='exported params (EMA, same as FM inference)',
                           original_mask='ck_labels[...,0]==0; unchanged standard task prompt only',
                           executable_dims=14,keep_reduction='mean horizon/dims then conditional sample mean',
                           teacher_trainable=False,teacher_parameter_bytes=sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(teacher))),f,indent=2)
        return result
    module.init_train_state=initialize
    trace=Path(trace_dir)/'keep_steps.jsonl'
    sink=trace.open('x',buffering=1)
    def record(step,keep,fm,frac):
        k,f=float(keep),float(fm);ratio=k/max(f,1e-30)
        row=dict(update_start=int(step),keep_raw=k,fm_raw=f,keep_to_fm=ratio,original_fraction=float(frac),
                 comparison='14D eligible conditional keep mean versus unchanged main 32D global FM')
        sink.write(json.dumps(row)+'\n');sink.flush()
        if not np.isfinite([k,f]).all() or ratio>100:
            raise RuntimeError('C KEEP_SCALE_STOP: raw keep > 100 * FM or nonfinite; do not adjust lambda automatically')
    optax,nnx_utils=module.optax,module.nnx_utils
    def step(config,rng,state,batch):
        policy=nnx.merge(state.model_def,state.params);policy.train()
        reference=nnx.merge(state.model_def,state.reference_params);reference.eval()
        teacher=nnx.merge(state.model_def,state.teacher_params);teacher.eval()
        def objective(model):
            observation,actions=batch['main'];key=jax.random.fold_in(rng,state.step)
            ordinary,metrics=model.compute_loss_and_metrics(key,observation,actions,train=True)
            aux,extra=auxiliary_loss(model,reference,batch['pair'],jax.random.fold_in(key,43027),
                                    beta=beta,preference_weight=preference_weight,winner_sft_weight=winner_sft_weight)
            keep,km=keep_loss(model,teacher,observation,actions,key)
            return jnp.mean(ordinary)+aux+keep_weight*keep,dict(metrics,**extra,**km,pref_aux_loss=aux)
        (loss,metrics),grads=nnx.value_and_grad(objective,argnums=nnx.DiffState(0,config.trainable_filter),has_aux=True)(policy)
        params=state.params.filter(config.trainable_filter)
        updates,opt_state=state.tx.update(grads,state.opt_state,params)
        nnx.update(policy,optax.apply_updates(params,updates));new_params=nnx.state(policy)
        updated=dataclasses.replace(state,step=state.step+1,params=new_params,opt_state=opt_state)
        if state.ema_decay is not None:
            updated=dataclasses.replace(updated,ema_params=jax.tree.map(lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,new_params))
        jax.debug.callback(record,state.step,metrics['keep_loss'],metrics['fm_loss'],metrics['keep_original_fraction'])
        # At smoke completion, report a real post-update #50 value on its same main
        # batch/noise. It is not a fixed validation set or a training-effect estimate.
        if config.num_train_steps==50:
            def post():
                obs,acts=batch['main'];key=jax.random.fold_in(rng,state.step)
                k,m=keep_loss(policy,teacher,obs,acts,key)
                _,f=policy.compute_loss_and_metrics(key,obs,acts,train=True)
                jax.debug.callback(record,state.step+1,k,f['fm_loss'],m['keep_original_fraction'])
                return k
            metrics['keep_after50']=jax.lax.cond(state.step==49,post,lambda:jnp.array(-1.,jnp.float32))
        kernels=nnx.state(policy,nnx.All(nnx.Param,nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),lambda _,x:x.value.ndim>1))
        return updated,dict(loss=loss,grad_norm=optax.global_norm(grads),param_norm=optax.global_norm(kernels),**metrics)
    module.train_step=step
