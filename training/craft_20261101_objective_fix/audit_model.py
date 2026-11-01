"""Actual new-subclass contracts 1/2/3/4/8; no old auxiliary equivalence claim."""
import objective_fixture
from objective_fixture import audit,fixture
from audit_memory import jax,jnp,nnx,np,pi0,maxdiff,flat
import json,sys,traceback
from pathlib import Path
def run():
    cfg, old, new, obs, actions, og, op, ng, np_ = fixture()
    tok,image=obs.tokenized_prompt,obs.images
    def objective(graph, p):
        model = nnx.merge(graph, p)
        loss, metrics = model.compute_loss_and_metrics(jax.random.key(41), obs, actions, train=False)
        return jnp.mean(loss), metrics
    print('Check new objective and unchanged demonstrated FM',flush=True)
    original=jax.jit(lambda p:objective(og,p))(op)
    optimized=jax.jit(lambda p:objective(ng,p))(np_)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(optimized))
    np.testing.assert_allclose(original[1]['fm_loss'],optimized[1]['fm_loss'],atol=2e-6,rtol=2e-5)
    parity=dict(note='Auxiliary objective intentionally changed; only FM/inference compare to old recipe',
                old_total=float(original[0]),new_total=float(optimized[0]),
                fm_loss_difference=float(abs(original[1]['fm_loss']-optimized[1]['fm_loss'])))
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
    try:result=run()
    except Exception:result=dict(status='FAIL',traceback=traceback.format_exc())
    print(json.dumps(result),flush=True)
    with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2)
    raise SystemExit(result['status']!='PASS')
