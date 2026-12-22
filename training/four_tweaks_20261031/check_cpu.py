"""Small numerical contracts for C and exact routing contracts for both D options."""
import dataclasses,json,sys,tempfile,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'training'),str(ROOT/'training/loss_variants'),str(Path(__file__).parent)]
import eae_config
eae_config.prepare_imports()
import jax,jax.numpy as jnp,numpy as np,optax
from flax import nnx
from openpi.shared import nnx_utils
from openpi.training.utils import TrainState
import keep_fm_runtime as k
from press_half_runtime import destination
checks={}
def check(name,condition):
 if not bool(condition):raise AssertionError(name)
 checks[name]='PASS'
# Production model uses exact same split and distributions; inspect full values.
obs=types.SimpleNamespace(ck_labels=jnp.array([[0,0,0,0,0,0],[1,0,0,0,0,0],[1,1,1,0,0,0]],jnp.float32))
oldprep=k.base_model.preprocess_observation
k.base_model.preprocess_observation=lambda rng,o,train:o
acts=jnp.arange(3*2*32,dtype=jnp.float32).reshape(3,2,32)*.0001
key=jax.random.key(42)
o,x,t,n=k.noised_main(obs,acts,key)
a,b,c=jax.random.split(key,3)
native_n=jax.random.normal(b,acts.shape);native_t=jax.random.beta(c,1.5,1,acts.shape[:-2])*.999+.001
check('identical_main_xt_noise_time',np.array_equal(n,native_n) and np.array_equal(t,native_t) and np.array_equal(x,native_t[:,None,None]*native_n+(1-native_t[:,None,None])*acts))
check('original_mask_excludes_step_and_CF',np.array_equal(k.original_mask(obs),[1,0,0]))
v=jnp.zeros_like(acts);tv=v.at[0,:,:14].set(2.).at[1,:,:14].set(999.).at[2,:,:14].set(777.).at[0,:,14:].set(9999.)
l,metrics=k.masked_keep(v,tv,k.original_mask(obs))
check('14D_conditional_mean_only_original',float(l)==4. and abs(float(metrics['keep_batch_mean'])-4/3)<1e-6)
_,(gs,gt)=jax.value_and_grad(lambda s,t:k.masked_keep(s,t,k.original_mask(obs))[0],argnums=(0,1))(v,tv)
check('teacher_stopgradient_and_padding_zero',np.count_nonzero(gt)==0 and np.count_nonzero(gs[1:])==0 and np.count_nonzero(gs[...,14:])==0 and np.count_nonzero(gs[0,:,:14])>0)
l,_=k.masked_keep(v,tv,jnp.zeros(3,bool));check('zero_eligible_finite_zero',float(l)==0.)
# Full fresh-state/update hook on a tiny NNX model: separate frozen references,
# actual optimizer, EMA and post-update #50 diagnostic execute under jit.
class Tiny(nnx.Module):
 def __init__(self):self.weight=nnx.Param(jnp.array([[.1]],jnp.float32))
 def velocity(self,x):return x*self.weight.value[0,0]
 def compute_loss_and_metrics(self,rng,o,a,train):
  _,x,t,n=k.noised_main(o,a,rng);v=self.velocity(x);e=jnp.mean((v-(n-a))**2,axis=-1)
  return e,{'fm_loss':jnp.mean(e)}
model=Tiny();params=nnx.state(model);tx=optax.adam(1e-3)
state=TrainState(step=jnp.array(0),params=params,model_def=nnx.graphdef(model),tx=tx,opt_state=tx.init(params),ema_decay=.99,ema_params=params)
sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]);shards=jax.tree.map(lambda x:sharding,state)
teacher_pure=jax.tree.map(lambda x:np.array(x,copy=True),params.to_pure_dict())
kept,ks=k.add_references(state,shards,teacher_pure)
check('teacher_reference_policy_distinct_allocations',np.asarray(kept.reference_params['weight'].value).tobytes()==np.asarray(state.params['weight'].value).tobytes() and kept.reference_params['weight'].value.unsafe_buffer_pointer()!=state.params['weight'].value.unsafe_buffer_pointer() and kept.teacher_params['weight'].value.unsafe_buffer_pointer()!=state.params['weight'].value.unsafe_buffer_pointer())
check('teacher_restore_does_not_mutate_policy',np.array_equal(state.params['weight'].value,np.array([[.1]],dtype=np.float32)))
# The same prepared object and same xt/time array objects go into both forwards.
calls=[]
def forward(m,o,x,t):calls.append((o,x,t));return m.velocity(x)
k.predict_velocity=forward
k.keep_loss(model,model,obs,acts,key)
check('student_teacher_share_exact_preprocessed_inputs',len(calls)==2 and all(calls[0][i] is calls[1][i] for i in range(3)))
# Observation fixture must be a pytree for the jitted update.
from openpi.models.model import Observation
fullobs=Observation(images={},image_masks={},state=jnp.zeros((3,32)),ck_labels=obs.ck_labels)
with tempfile.TemporaryDirectory(dir=ROOT/'validation/four_tweaks_20261031') as d:
 module=types.SimpleNamespace(_data_loader=types.SimpleNamespace(create_data_loader=lambda *a,**kw:None),init_train_state=lambda *a,**kw:(state,shards),optax=optax,nnx_utils=nnx_utils)
 k.auxiliary_loss=lambda *a,**kw:(jnp.array(0.),{'pref_fake_fixture':jnp.array(0.)})
 k.install(module,pack='unused',pair_batch_size=8,trace_dir=d,teacher_path='unused')
 config=types.SimpleNamespace(trainable_filter=nnx.Param,num_train_steps=50)
 step=jax.jit(lambda st:module.train_step(config,key,st,{'main':(fullobs,acts),'pair':None}))
 new,info=step(kept);jax.block_until_ready(new)
 check('real_train_update_frozen_teachers_unchanged',np.array_equal(new.reference_params['weight'].value,kept.reference_params['weight'].value) and np.array_equal(new.teacher_params['weight'].value,kept.teacher_params['weight'].value) and not np.array_equal(new.params['weight'].value,kept.params['weight'].value))
 final,info=step(dataclasses.replace(new,step=jnp.array(49)));jax.block_until_ready(final)
 check('post_update50_metric_runs',float(info['keep_after50'])>=0)
 jax.effects_barrier()
 rows=[json.loads(x) for x in (Path(d)/'keep_steps.jsonl').read_text().splitlines()]
 check('step0_step50_raw_metrics_recorded',0 in [r['update_start'] for r in rows] and 50 in [r['update_start'] for r in rows])
# Both options preserve all other original indices; all press frames kept once.
base=549787;total=733049;old_press=0;new_press=0;changed=[]
for i in range(total):
 old=('standard',i) if i<base else ('cf',(i-base)%83600)
 a=destination(i,base,83600,'standard_fixed');b=destination(i,base,83600,'return_standard')
 ispress=old[0]=='cf' and old[1]>=82800
 old_press+=ispress;new_press+=(a[0]=='cf' and a[1]>=82800)
 if a!=old:
  check('changed_only_press_occurrences',ispress and a[0]=='cf' and a[1]<73955 and b[0]=='standard')
  changed.append(i)
check('press_exposure_exactly_half_whole_router',old_press==1600 and new_press==800 and len(changed)==800)
k.base_model.preprocess_observation=oldprep
out=dict(status='PASS',checks=checks,backend=jax.default_backend(),devices=[str(d) for d in jax.devices()],full_3B_gpu_smoke=False,old_preference_auxiliary='Production unchanged function reused; tiny update fixture replaces aux with zero only to isolate keep state/update contract')
with (ROOT/'validation/four_tweaks_20261031/CPU_ACCEPTANCE.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
