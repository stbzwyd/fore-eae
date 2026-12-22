import dataclasses
import sys
from pathlib import Path
import types
import unittest
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t_paired_runtime import Toy,observation,nnx,jax,jnp,base,runtime
import optax
from openpi.shared import nnx_utils
from openpi.training.utils import TrainState


def regular_loss(self,key,obs,actions,train=True):
    v=self.action_out_proj(jnp.broadcast_to(obs.tokenized_prompt[:,:1,None],actions.shape).astype(jnp.float32))
    fm=jnp.mean(jnp.square(v-actions),axis=-1)
    return fm,{'fm_loss':jnp.mean(fm)}
Toy.compute_loss_and_metrics=regular_loss


class Tests(unittest.TestCase):
    def test_actual_optimizer_and_ema_contract_in_both_modes(self):
        for mode in ('paired','common'):
            model=Toy();graph,params=nnx.split(model)
            tx=optax.sgd(.01)
            state=TrainState(step=jnp.array(0),params=params,model_def=graph,tx=tx,opt_state=tx.init(params),ema_decay=.9,ema_params=params)
            cfg=types.SimpleNamespace(trainable_filter=nnx.Param)
            module=types.SimpleNamespace(nnx=nnx,optax=optax,nnx_utils=nnx_utils,train_step=None,_data_loader=types.SimpleNamespace(create_data_loader=lambda *a,**kw:None))
            runtime.install(module,pack='/unused',mode=mode,pair_weight=.1,pair_batch_size=8,trace_dir='/unused')
            oa,ob=observation(1),observation(2);aa=jnp.zeros((2,3,32));ab=aa.at[:,:,:14].set(.01)
            batch={'main':(oa,aa),'pair':(oa,aa,ob,ab,jnp.ones((2,3),bool))}
            with mock.patch.object(base,'preprocess_observation',side_effect=lambda rng,x,train:x):
                updated,info=module.train_step(cfg,jax.random.key(8),state,batch)
            self.assertEqual(int(updated.step),1)
            self.assertTrue(bool(jnp.isfinite(info['loss'])))
            self.assertGreater(float(info['grad_norm']),0)
            self.assertFalse(bool(jnp.array_equal(updated.params['action_out_proj']['kernel'].value,state.params['action_out_proj']['kernel'].value)))
            expected=.9*state.params['action_out_proj']['kernel'].value+.1*updated.params['action_out_proj']['kernel'].value
            self.assertTrue(bool(jnp.allclose(updated.ema_params['action_out_proj']['kernel'].value,expected)))
if __name__=='__main__':unittest.main()
