"""CPU contracts and loss/gradient parity on an actual small Gemma transformer."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import json
from pathlib import Path
import sys
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from openpi.models import gemma, pi0
from craft_model_20261031 import CraftPi0, CraftPi0Config, base_model
from craft_memory_20261101 import CraftMemoryPi0

class Image(nnx.Module):
    def __init__(self, rngs):
        self.proj = nnx.Linear(3, 16, rngs=rngs)
    def __call__(self, image, train=False):
        return self.proj(jnp.mean(image, axis=(1, 2)))[:, None], None

class TinyInit:
    def __init__(self, config, *, rngs):
        base_model.BaseModel.__init__(self, config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = True
        self.craft_config = config
        small = gemma.Config(width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8)
        llm = pi0.nnx_bridge.ToNNX(gemma.Module(configs=[small, small], embed_dtype=config.dtype, adarms=True))
        llm.lazy_init(rngs=rngs, method='init', use_adarms=[False, True])
        self.PaliGemma = nnx.Dict(llm=llm, img=Image(rngs))
        self.action_in_proj = nnx.Linear(config.action_dim, 16, rngs=rngs)
        self.action_out_proj = nnx.Linear(16, config.action_dim, rngs=rngs)
        self.time_mlp_in = nnx.Linear(16, 16, rngs=rngs)
        self.time_mlp_out = nnx.Linear(16, 16, rngs=rngs)
        self.craft_skill = nnx.Param(.02*jax.random.normal(rngs.params(), (2, 16)))
        self.craft_state = nnx.Param(.02*jax.random.normal(rngs.params(), (2, 16)))

class Original(TinyInit, CraftPi0): pass
class Optimized(TinyInit, CraftMemoryPi0): pass

def maxdiff(a, b):
    return max(float(np.max(np.abs(np.asarray(x).astype(float)-np.asarray(y).astype(float))))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))

def flat(state):
    return traverse_util.flatten_dict(state.to_pure_dict(), sep='/')

def fixture():
    gemma.PALIGEMMA_VOCAB_SIZE = 128
    cfg = CraftPi0Config(pi05=True, action_dim=4, action_horizon=3, max_token_len=6,
                        dtype='float32', craft_skill_queries=2, craft_state_queries=2, craft_aux_samples=2)
    old, new = [cls(cfg, rngs=nnx.Rngs(42)) for cls in [Original, Optimized]]
    # Fresh Gemma adaRMS gates are zero, so an untouched dummy cannot exercise
    # language/query gradients. A trained B0 does not have these zero gates.
    # Set identical nonzero gates ONLY in this CPU fixture; training still
    # restores the untouched B0 checkpoint through its original weight loader.
    for model in [old,new]:
        state=nnx.state(model)
        values=flat(state)
        gates=0
        for name,value in list(values.items()):
            if '_norm_1/' in name and name.endswith('/Dense_0/bias'):
                values[name]=value.at[...,2*value.shape[-1]//3:].set(.3)
                gates+=1
        assert gates>=2, 'CPU fixture must exercise nonzero action attention gates'
        state.replace_by_pure_dict(traverse_util.unflatten_dict(values,sep='/'))
        nnx.update(model,state)
    old.train(); new.train()
    og, op = nnx.split(old); ng, np_ = nnx.split(new)
    assert maxdiff(op, np_) == 0
    spec, acts = cfg.inputs_spec(batch_size=2)
    obs = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), spec)
    image = {k: jax.random.uniform(jax.random.key(i), v.shape, minval=-1, maxval=1)
             for i, (k, v) in enumerate(obs.images.items())}
    mask = {k: jnp.ones((2,), bool) for k in image}
    tok = jnp.array([[1, 2, 3, 4, 0, 0], [5, 6, 7, 8, 0, 0]], jnp.int32)
    tmask = tok != 0
    obs = obs.replace(images=image, image_masks=mask, tokenized_prompt=tok, tokenized_prompt_mask=tmask,
        craft_valid=jnp.ones(2), craft_state_tokenized_prompt=tok+10,
        craft_state_tokenized_prompt_mask=tmask, craft_pos_images=jax.tree.map(lambda x:x*.7, image),
        craft_pos_image_masks=mask, craft_pos_tokenized_prompt=tok+1, craft_pos_tokenized_prompt_mask=tmask,
        craft_neg_tokenized_prompt=jnp.stack([tok+2,tok+3,tok+4], axis=1),
        craft_neg_tokenized_prompt_mask=jnp.stack([tmask]*3, axis=1),
        craft_neg_valid=jnp.array([[1.,1.,1.],[1.,0.,1.]]), craft_cf_index=jnp.array([0,2]),
        craft_ref_valid=jnp.ones(2), craft_ref_images=jax.tree.map(lambda x:x*.4, image),
        craft_ref_image_masks=mask, craft_ref_state_tokenized_prompt=tok+20,
        craft_ref_state_tokenized_prompt_mask=tmask,
        craft_ref_actions=jax.random.normal(jax.random.key(9), acts.shape),
        craft_ref_tmask=jnp.array([[1.,1.,0.],[1.,1.,1.]]),
        craft_anchor_tmask=jnp.array([[1.,0.,0.],[1.,1.,1.]]),
        craft_pres_tokenized_prompt=tok+5, craft_pres_tokenized_prompt_mask=tmask)
    actions = jax.random.normal(jax.random.key(8), acts.shape)
    return cfg, old, new, obs, actions, og, op, ng, np_

def run():
    cfg, old, new, obs, actions, og, op, ng, np_ = fixture()
    tok,image=obs.tokenized_prompt,obs.images
    def objective(graph, p):
        model = nnx.merge(graph, p)
        loss, metrics = model.compute_loss_and_metrics(jax.random.key(41), obs, actions, train=False)
        return jnp.mean(loss), metrics
    print('Compare full objective and every parameter gradient', flush=True)
    original = jax.jit(jax.value_and_grad(lambda p:objective(og,p), has_aux=True))(op)
    optimized = jax.jit(jax.value_and_grad(lambda p:objective(ng,p), has_aux=True))(np_)
    parity = dict(loss_metric_max_abs_diff=maxdiff(original[0],optimized[0]),
                  gradient_max_abs_diff=maxdiff(original[1],optimized[1]))
    for x, y in zip(jax.tree.leaves(original),jax.tree.leaves(optimized),strict=True):
        np.testing.assert_allclose(x,y,atol=2e-5,rtol=2e-4)
    print('PARITY', parity, flush=True)
    def prefix_contract(parameters, observation):
        # Dynamic parameters and observations, like the production train step.
        # Capturing the entire model in a zero-argument JIT lets XLA constant
        # fold different subgraphs; that is not a valid bitwise mask check.
        m = nnx.merge(ng, parameters)
        tokens, mask_, ar = m.embed_prefix(observation)
        (hidden,_),_ = m.PaliGemma.llm([tokens,None],
            mask=pi0.make_attn_mask(mask_,ar),positions=jnp.cumsum(mask_,axis=1)-1)
        kv, pos, with_query = m._query_kv(observation,m.craft_skill.value,return_hidden=True)
        return hidden, with_query[:,:tokens.shape[1]], kv, pos
    hidden, prefix, kv, pos = jax.jit(prefix_contract)(np_,obs)
    np.testing.assert_array_equal(hidden,prefix)
    state,_ = new._query_kv(obs,new.craft_state.value,text=False)
    other,_ = new._query_kv(obs.replace(tokenized_prompt=tok+40),new.craft_state.value,text=False)
    assert maxdiff(state,other)==0
    changed,_ = new._query_kv(obs.replace(craft_state_tokenized_prompt=tok+30),new.craft_state.value,text=False)
    assert maxdiff(state,changed)>0
    time = jnp.full((2,),.5)
    v = new._velocity(obs,kv,state,actions,time,pos)
    other_v = new._velocity(obs.replace(tokenized_prompt=tok+40,images=jax.tree.map(jnp.zeros_like,image)),kv,state,actions,time,pos)
    np.testing.assert_array_equal(v,other_v)
    print('Contracts 1, 2, 3 passed; checking gradient routing',flush=True)
    def metric_grad(name):
        return flat(jax.jit(jax.grad(lambda p: objective(ng,p)[1][name]))(np_))
    skill=metric_grad('craft_skill')
    assert np.max(abs(skill['craft_state']))==0
    cf=flat(jax.jit(jax.grad(lambda p: objective(ng,p)[1]['craft_change']+objective(ng,p)[1]['craft_pres']))(np_))
    action_keys=[k for k in cf if k.startswith(('action_','time_mlp_')) or
                 (k.startswith('PaliGemma/llm/') and any(x.endswith('_1') for x in k.split('/')))]
    assert action_keys
    assert all(np.max(abs(cf[k]))==0 for k in action_keys)
    assert np.max(abs(cf['craft_skill']))>0, 'CF must reach skill queries'
    fm=metric_grad('fm_loss')
    assert np.max(abs(fm['craft_skill']))>0 and np.max(abs(fm['craft_state']))>0
    noise=jax.random.normal(jax.random.key(3),actions.shape)
    sample=jax.jit(lambda: new.sample_actions(jax.random.key(1),obs,num_steps=2,noise=noise))()
    sample2=jax.jit(lambda: new.sample_actions(jax.random.key(1),obs,num_steps=2,noise=noise))()
    np.testing.assert_array_equal(sample,sample2)
    original_sample=old.sample_actions(jax.random.key(1),obs,num_steps=2,noise=noise)
    np.testing.assert_allclose(sample,original_sample,atol=2e-5,rtol=2e-4)
    assert sample.shape==actions.shape and np.isfinite(sample).all()
    return dict(status='PASS',contracts=[1,2,3,4,8],parity=parity,
        exact_prefix_difference=0,state_instruction_difference=0,
        state_change_difference=maxdiff(state,changed),bottleneck_difference=0,
        cf_action_gradient_max=0,cf_skill_gradient_max=float(np.max(abs(cf['craft_skill']))),
        skill_state_gradient_max=0,sample_shape=list(sample.shape),
        sample_original_difference=maxdiff(sample,original_sample))

if __name__=='__main__':
    try: result=run()
    except Exception: result=dict(status='FAIL',traceback=traceback.format_exc())
    print(json.dumps(result),flush=True)
    with Path(sys.argv[1]).open('x') as f: json.dump(result,f,indent=2)
    raise SystemExit(result['status']!='PASS')
