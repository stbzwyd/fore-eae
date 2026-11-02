"""CPU wiring/sampling parity on actual small Gemma, not trained-policy evidence."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training/craft_20261101_objective_fix'))
from objective_fixture import fixture
import jax
import jax.numpy as jnp
import numpy as np
from diagnostic import prepare_pair, sample_cases, summarize, velocity_cases


def run():
    cfg,old,model,obs,actions,*_=fixture()
    obs_b=obs.replace(tokenized_prompt=obs.tokenized_prompt+3)
    pair=prepare_pair(model,obs,obs_b,checkpoint_identity='CPU random tiny Gemma fixture; not a checkpoint')
    noise=jax.random.normal(jax.random.key(42),actions.shape)
    values=sample_cases(model,pair,noise,num_steps=2,layer_groups=[(0,),(1,),(0,1)])
    native_a=model.sample_actions(jax.random.key(0),obs,num_steps=2,noise=noise)
    native_b=model.sample_actions(jax.random.key(0),obs_b,num_steps=2,noise=noise)
    for got,expected in [(values['AA'],native_a),(values['BB'],native_b),
                         (values['AA'],values['AB']),(values['BB'],values['BA']),
                         (values['patch_A_with_B:0,1'],values['BB']),
                         (values['revert_B_to_A:0,1'],values['AA'])]:
        np.testing.assert_allclose(got,expected,atol=2e-5,rtol=2e-4)
    report=summarize(pair,values,sampled_actions=True)
    assert report['state_cache_max_abs']==0
    assert report['skill_cache_max_abs']>0
    assert report['responses']['BB']['delta_l2']>0
    same=prepare_pair(model,obs,obs,checkpoint_identity='CPU fixture')
    v=velocity_cases(model,same,noise,jnp.full((2,),.5),layer_groups=[(0,1)])
    for value in v.values(): np.testing.assert_array_equal(value,v['AA'])
    return dict(status='PASS',scope='CPU actual tiny Gemma architecture; not real checkpoint or behavior',
                native_sample_max_abs_diff=float(np.max(np.abs(np.asarray(values['AA']-native_a)))),
                same_prompt_exact=True,report=report)


if __name__=='__main__':
    try: result=run()
    except Exception: result=dict(status='FAIL',error=traceback.format_exc())
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    raise SystemExit(result['status']!='PASS')
