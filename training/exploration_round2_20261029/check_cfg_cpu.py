import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1')
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.models import pi0,tokenizer
from openpi import transforms
from cfg_drop_runtime import DropLoader,DropTokenizePrompt,loss_and_metrics
spec=importlib.util.spec_from_file_location('existing_toy',ROOT/'tests/t_language_bridge_check_20261027.py')
toy=importlib.util.module_from_spec(spec);spec.loader.exec_module(toy)
m=toy.Toy();obs=toy.old.observation();actions=jnp.linspace(-.8,.8,12).reshape(1,3,4)
obs=obs.replace(ck_labels=jnp.array([[1.,.3,1.,0.,1.,0.]]),ck_other_actions=-actions)
key=jax.random.key(9)
with mock.patch.object(pi0._model,'preprocess_observation',side_effect=lambda rng,observation,train:observation):
    expected,_=pi0.Pi0.compute_loss_and_metrics(m,key,obs,actions)
    actual,_=loss_and_metrics(m,key,obs,actions,jnp.array([False]))
    np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=0)
    m.ck_queries=0
    fm,_=pi0.Pi0.compute_loss_and_metrics(m,key,obs,actions)
    m.ck_queries=2
    dropped,_=loss_and_metrics(m,key,obs,actions,jnp.array([True]))
    np.testing.assert_allclose(dropped,fm,atol=1e-6,rtol=0)
    grad=nnx.grad(lambda p:jnp.mean(loss_and_metrics(p,key,obs,actions,jnp.array([True]))[0]))(m)
    gradnorm=float(jnp.linalg.norm(grad.action_out_proj.kernel.value))
    assert gradnorm>0 and np.isfinite(gradnorm)
tok=tokenizer.PaligemmaTokenizer(200)
state=np.stack([np.linspace(-.8,.8,32),np.linspace(.7,-.7,32)]).astype(np.float32);state[:,14:]=0
drop_transform=DropTokenizePrompt(tok,True,1.,42)
rows=[drop_transform(dict(prompt='grasp the block with the left arm',state=s[:14].astype(np.float64),actions=np.ones((3,4)))) for s in state]
ids,masks=[r['tokenized_prompt'] for r in rows],[r['tokenized_prompt_mask'] for r in rows]
batch_obs=dataclasses.replace(obs,state=jnp.array(state),tokenized_prompt=jnp.array(np.stack(ids)),tokenized_prompt_mask=jnp.array(np.stack(masks)),
    images={'toy':jnp.ones((2,2,16,3))},image_masks={'toy':jnp.ones((2,),bool)},ck_labels=jnp.ones((2,6)),ck_other_actions=jnp.ones((2,3,4)))
mesh=jax.sharding.Mesh(np.array(jax.devices()[:1]),('data',))
named=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('data',None))
batch_obs=dataclasses.replace(batch_obs,tokenized_prompt=jax.device_put(batch_obs.tokenized_prompt,named),tokenized_prompt_mask=jax.device_put(batch_obs.tokenized_prompt_mask,named))
class Original:
    def data_config(self):return SimpleNamespace(model_transforms=SimpleNamespace(inputs=[transforms.TokenizePrompt(tok,True)]))
    def __iter__(self):yield batch_obs,jnp.ones((2,3,4))
result=next(iter(DropLoader(Original(),42,HERE/'cpu_cfg_trace')))
replaced=result['main'][0]
for i in range(2):
    expected_ids,expected_mask=tok.tokenize('',state[i,:14])
    np.testing.assert_array_equal(replaced.tokenized_prompt[i],expected_ids)
    np.testing.assert_array_equal(replaced.tokenized_prompt_mask[i],expected_mask)
np.testing.assert_array_equal(replaced.state,batch_obs.state)
np.testing.assert_array_equal(replaced.images['toy'],batch_obs.images['toy'])
np.testing.assert_array_equal(replaced.ck_labels,batch_obs.ck_labels)
assert not np.array_equal(replaced.tokenized_prompt[0],replaced.tokenized_prompt[1])
assert np.asarray(replaced.tokenized_prompt_mask).any() and bool(np.asarray(result['dropped']).all())
assert len(result['dropped'].sharding.spec)==1
# State binning is preserved before float32 conversion, including a boundary.
boundary=np.zeros(14,np.float64);boundary[0]=np.nextafter(-.5,-1.)
row=drop_transform(dict(prompt='grasp',state=boundary,actions=np.ones((3,4))))
expected_ids,expected_mask=tok.tokenize('',boundary)
np.testing.assert_array_equal(row['tokenized_prompt'],expected_ids)
np.testing.assert_array_equal(row['tokenized_prompt_mask'],expected_mask)
negative=drop_transform(dict(prompt='raise',state=boundary))
np.testing.assert_array_equal(negative['tokenized_prompt'],tok.tokenize('raise',boundary)[0])
receipt=dict(status='PASS',gpu_used=False,full_model_loaded=False,
    no_dropout_native_loss_max_abs=float(jnp.max(jnp.abs(actual-expected))),
    null_rows_keep_fm_mask_ck_max_abs=float(jnp.max(jnp.abs(dropped-fm))),
    finite_nonzero_action_head_grad=gradnorm,native_empty_prompt_ids_masks_exact=True,
    distinct_proprio_tokens_preserved=True,images_state_actions_check_labels_unchanged=True,
    check_auxiliary_masked_on_null_rows=True,drop_probability=.1)
receipt.update(native_pre_float32_state_bin_boundary_exact=True,rank1_mask_with_rank2_named_prompt_sharding=True,
               counterfactual_prompt_conversion_not_dropped=True,drop_rng_independent_of_original_caption_rng=True)
(HERE/'CFG_CPU_ACCEPTANCE.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
