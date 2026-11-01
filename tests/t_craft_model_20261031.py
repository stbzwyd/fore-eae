"""CRAFT contracts 1–4/8 with real two-expert Gemma at CPU test width."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import json
from pathlib import Path
import sys
import unittest
from unittest import mock
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from flax import traverse_util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tests'))
import t_language_cfg_20261027 as tiny
import craft_model_20261031 as m

EVIDENCE = {}


class Toy(m.CraftPi0):
    def __init__(self):
        tiny.Policy.__init__(self)
        self.craft_config = m.CraftPi0Config(pi05=True, action_dim=4, action_horizon=3,
            max_token_len=4, craft_skill_queries=2, craft_state_queries=2, craft_aux_samples=1)
        self.craft_skill = nnx.Param(jnp.sin(jnp.arange(32).reshape(2,16))*.02)
        self.craft_state = nnx.Param(jnp.cos(jnp.arange(32).reshape(2,16))*.02)

    embed_prefix = tiny.Policy.embed_prefix


def observation():
    old = tiny.tiny.observation()
    d = {k: getattr(old, k) for k in m.BASE_FIELDS}
    obs = m.CraftObservation(**d, craft_valid=jnp.ones(1),
        craft_state_tokenized_prompt=jnp.array([[2,3,6,0]]), craft_state_tokenized_prompt_mask=old.tokenized_prompt_mask,
        craft_pos_images=old.images, craft_pos_image_masks=old.image_masks, craft_pos_state=old.state,
        craft_pos_tokenized_prompt=old.tokenized_prompt, craft_pos_tokenized_prompt_mask=old.tokenized_prompt_mask,
        craft_neg_tokenized_prompt=jnp.array([[[2,4,5,0],[2,7,8,0],[2,9,4,0]]]),
        craft_neg_tokenized_prompt_mask=jnp.broadcast_to(old.tokenized_prompt_mask[:,None],(1,3,4)),
        craft_neg_valid=jnp.ones((1,3)), craft_neg_kind=jnp.array([[0,1,2]]), craft_cf_index=jnp.array([0]),
        craft_ref_valid=jnp.ones(1), craft_ref_match=jnp.ones(1,jnp.int32), craft_ref_images=old.images,
        craft_ref_image_masks=old.image_masks, craft_ref_state=old.state,
        craft_ref_state_tokenized_prompt=jnp.array([[2,3,6,0]]),
        craft_ref_state_tokenized_prompt_mask=old.tokenized_prompt_mask,
        craft_ref_actions=jnp.linspace(-.1,.2,12).reshape(1,3,4), craft_ref_tmask=jnp.array([[1,1,0.]]),
        craft_pres_tokenized_prompt=jnp.array([[4,8,9,5]]), craft_pres_tokenized_prompt_mask=jnp.ones((1,4),bool),
        craft_anchor_tmask=jnp.array([[1,1,0.]]))
    return obs


def maximum(a,b):
    return max(float(jnp.max(jnp.abs(x-y))) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.prototype = Toy()

    def setUp(self):
        self.model = nnx.clone(self.prototype); self.obs = observation()
        self.preprocess = mock.patch.object(m, 'preprocess', lambda o,rng=None,train=False:o)
        self.preprocess.start(); self.addCleanup(self.preprocess.stop)

    def test_1_prefix_isolation(self):
        tok, mask, ar = self.model.embed_prefix(self.obs)
        (old,_), _ = self.model.PaliGemma.llm([tok,None], mask=m.pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        _,_,new = self.model._query_kv(self.obs,self.model.craft_skill.value,return_hidden=True)
        diff=maximum(old,new[:,:tok.shape[1]])
        EVIDENCE['1_prefix_max_abs_diff']=diff; self.assertEqual(diff,0)

    def test_2_state_independence(self):
        q=self.model.craft_state.value
        old,_=self.model._query_kv(self.obs,q,text=False)
        changed=self.obs.replace(tokenized_prompt=self.obs.tokenized_prompt+17)
        new,_=self.model._query_kv(changed,q,text=False)
        diff=maximum(old,new); self.assertEqual(diff,0)
        changed=self.obs.replace(craft_state_tokenized_prompt=self.obs.craft_state_tokenized_prompt+8)
        new,_=self.model._query_kv(changed,q,text=False)
        state_diff=maximum(old,new); self.assertGreater(state_diff,0)
        EVIDENCE['2_state']={'instruction_diff':diff,'state_diff':state_diff}

    def test_3_bottleneck(self):
        o,s,t,pos=self.model._prepare(self.obs)
        x=jnp.ones((1,3,4)); time=jnp.array([.6])
        a=self.model._velocity(o,s,t,x,time,pos)
        o=o.replace(images=jax.tree.map(lambda x:x+10,o.images),tokenized_prompt=o.tokenized_prompt+7)
        b=self.model._velocity(o,s,t,x,time,pos)
        diff=maximum(a,b); self.assertEqual(diff,0); EVIDENCE['3_bottleneck_diff']=diff

    def test_4_gradient_routes(self):
        a=jnp.linspace(-1,1,12).reshape(1,3,4)
        def loss(model,which):
            _,metrics=model.compute_loss_and_metrics(jax.random.key(9),self.obs,a)
            return metrics[which] if which!='cf' else metrics['craft_change']+metrics['craft_pres']
        norms={}
        for kind in ['craft_skill','cf','fm_loss']:
            grad=nnx.grad(lambda model:loss(model,kind))(self.model)
            flat=traverse_util.flatten_dict(grad.to_pure_dict(),sep='/')
            norm=lambda values:float(jnp.sqrt(sum(jnp.sum(x*x) for x in values)))
            action=[v for k,v in flat.items() if k.startswith(('action_','time_mlp_')) or ('PaliGemma/llm/' in k and '_1/' in k)]
            norms[kind]=dict(skill=norm([flat['craft_skill']]),state=norm([flat['craft_state']]),action=norm(action))
        EVIDENCE['4_gradients']=norms
        self.assertEqual(norms['craft_skill']['state'],0)
        self.assertEqual(norms['cf']['action'],0)
        self.assertGreater(norms['cf']['skill'],0)
        self.assertGreater(norms['fm_loss']['skill'],0)
        self.assertGreater(norms['fm_loss']['state'],0)

    def test_8_sampling_and_first_candidate_roundtrip(self):
        noise=jnp.linspace(-1,1,12).reshape(1,3,4)
        a=self.model.sample_actions(jax.random.key(4),self.obs,noise=noise)
        b=self.model.sample_actions(jax.random.key(4),self.obs,noise=noise)
        c,_=self.model.sample_and_check(self.obs,noise[:,None])
        self.assertEqual(a.shape,(1,3,4)); self.assertTrue(np.isfinite(a).all())
        self.assertEqual(maximum(a,b),0);self.assertEqual(maximum(a,c[:,0]),0)
        EVIDENCE['8_sample']={'shape':list(a.shape),'deterministic_diff':maximum(a,b),'check_api_diff':maximum(a,c[:,0])}


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'training/craft_20261031/CPU_MODEL.json'
    with path.open('x') as f:json.dump(dict(status='PASS' if result.wasSuccessful() else 'FAIL',evidence=EVIDENCE,
                                          tests=result.testsRun,failures=len(result.failures),errors=len(result.errors)),f,indent=2)
    raise SystemExit(not result.wasSuccessful())
