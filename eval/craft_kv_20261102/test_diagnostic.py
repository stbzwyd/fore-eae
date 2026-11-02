"""Small NumPy contracts; these do not validate a trained robot policy."""
import dataclasses
import json
import unittest

import numpy as np
from diagnostic import (ExpertPair, action_response, expert_alignment, prepare_pair,
                        replace_layers, sample_cases, summarize, velocity_cases)


@dataclasses.dataclass(frozen=True)
class Observation:
    images: dict
    image_masks: dict
    state: np.ndarray
    tokenized_prompt: np.ndarray
    tokenized_prompt_mask: np.ndarray
    craft_state_tokenized_prompt: np.ndarray
    craft_state_tokenized_prompt_mask: np.ndarray


class ToyModel:
    """Two-layer decoder with known language response; no trained semantics."""
    def _prepare(self, obs, train=False):
        score = obs.tokenized_prompt.sum(axis=-1)
        state = obs.state.sum(axis=-1)
        skill = np.stack([score,2*score])[:,:,None,None,None].astype(float)
        state = np.stack([state,state])[:,:,None,None,None].astype(float)
        pos = obs.tokenized_prompt_mask.sum(axis=-1)+2
        return obs,(skill,skill.copy()),(state,state.copy()),pos
    def _velocity(self, obs,skill,state,x,time,pos):
        value = skill[0].sum(axis=(0,2,3,4))+state[0].sum(axis=(0,2,3,4))
        return x*.1+value[:,None,None]*np.ones_like(x)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.model=ToyModel()
        self.a=Observation(dict(cam=np.zeros((1,2,2,3))),dict(cam=np.ones(1,bool)),np.zeros((1,14)),
                           np.array([[1,2,0]]),np.array([[True,True,False]]),
                           np.array([[10,20,0]]),np.array([[True,True,False]]))
        self.b=dataclasses.replace(self.a,tokenized_prompt=np.array([[3,4,0]]))
        self.noise=np.zeros((1,3,32))
    def test_identity_and_state_wiring(self):
        same=prepare_pair(self.model,self.a,self.a,checkpoint_identity='toy')
        values=sample_cases(self.model,same,self.noise,layer_groups=[(0,1)])
        for value in values.values(): np.testing.assert_array_equal(value,values['AA'])
        pair=prepare_pair(self.model,self.a,self.b,checkpoint_identity='toy')
        values=sample_cases(self.model,pair,self.noise)
        np.testing.assert_array_equal(values['AA'],values['AB'])
        np.testing.assert_array_equal(values['BA'],values['BB'])
        self.assertFalse(np.array_equal(values['AA'],values['BB']))
        r=summarize(pair,values,sampled_actions=True)
        self.assertEqual(r['state_cache_max_abs'],0)
        self.assertNotIn('expert_alignment',r)
        json.dumps(r,allow_nan=False)
    def test_layer_patch_endpoints_and_no_mutation(self):
        pair=prepare_pair(self.model,self.a,self.b,checkpoint_identity='toy')
        before=pair.skill_a[0].copy()
        values=velocity_cases(self.model,pair,self.noise,np.array([.5]),layer_groups=[(0,1)])
        np.testing.assert_array_equal(values['patch_A_with_B:0,1'],values['BB'])
        np.testing.assert_array_equal(values['revert_B_to_A:0,1'],values['AA'])
        np.testing.assert_array_equal(before,pair.skill_a[0])
        with self.assertRaises(ValueError): replace_layers(pair.skill_a,pair.skill_b,[2])
    def test_position_and_state_guards(self):
        changed=dataclasses.replace(self.b,tokenized_prompt_mask=np.array([[True,True,True]]))
        with self.assertRaisesRegex(ValueError,'RoPE'): prepare_pair(self.model,self.a,changed,checkpoint_identity='toy')
        changed=dataclasses.replace(self.b,state=np.ones((1,14)))
        with self.assertRaisesRegex(ValueError,'Observed state'): prepare_pair(self.model,self.a,changed,checkpoint_identity='toy')
        changed=dataclasses.replace(self.b,images=dict(other_camera=self.a.images['cam']))
        with self.assertRaisesRegex(ValueError,'Observed state'): prepare_pair(self.model,self.a,changed,checkpoint_identity='toy')
        pair=prepare_pair(self.model,self.a,self.b,checkpoint_identity='toy')
        with self.assertRaisesRegex(ValueError,'Cross-model'): sample_cases(ToyModel(),pair,self.noise)
    def test_only_executed_dimensions_and_frames(self):
        a=np.zeros((1,3,32));b=a.copy();b[...,14:]=100;b[:,2,:14]=100
        r=action_response(a,b,time_mask=np.array([[1,1,0]]))
        self.assertEqual(r['delta_rms'],0)
        self.assertIsNone(action_response(a,b,time_mask=np.zeros((1,3)))['delta_rms'])
        with self.assertRaisesRegex(ValueError,'Time mask'): action_response(a,b,time_mask=np.full((1,3),.5))
    def test_reference_provenance_and_zero_difference(self):
        a=np.zeros((1,3,32));b=a+1
        ref=ExpertPair(a,a,np.ones((1,3),bool),True,True,'unit fixture only')
        self.assertIsNone(expert_alignment(a,b,ref)['cosine'])
        ref=dataclasses.replace(ref,actions_b=b)
        self.assertAlmostEqual(expert_alignment(a,b,ref)['cosine'],1)
        ref14=dataclasses.replace(ref,actions_a=a[...,:14],actions_b=b[...,:14])
        self.assertAlmostEqual(expert_alignment(a,b,ref14)['cosine'],1)
        with self.assertRaises(ValueError): expert_alignment(a,b,dataclasses.replace(ref,same_start_state_verified=False))
        pair=prepare_pair(self.model,self.a,self.b,checkpoint_identity='toy')
        cases=velocity_cases(self.model,pair,self.noise,np.ones(1))
        with self.assertRaisesRegex(ValueError,'sampled actions'): summarize(pair,cases,expert_pair=ref)
    def test_flow_sign(self):
        pair=prepare_pair(self.model,self.a,self.b,checkpoint_identity='toy')
        velocities=velocity_cases(self.model,pair,self.noise,np.ones(1),layer_groups=[])
        actions=sample_cases(self.model,pair,self.noise,num_steps=1,layer_groups=[])
        np.testing.assert_allclose(actions['BB']-actions['AA'],-(velocities['BB']-velocities['AA']))


if __name__=='__main__': unittest.main()
