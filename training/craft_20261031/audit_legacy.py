"""Contract 7: real FM policy CPU service parity before/after scoped adapters."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[8:16]))
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import jax

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0,str(ROOT/'training/loss_variants'))
sys.path.insert(0,str(ROOT/'eval'))
from openpi.policies import policy_config
from language_bridge_check_model_20261027 import add_bridge_to_train_config


def run():
    _,plain=eae_config.build_config(variant='base',exp_name='craft_cpu_plain')
    _,check=eae_config.build_config(variant='check',exp_name='craft_cpu_check',overrides={'ck_counterfactual_prompt':False})
    bridge=add_bridge_to_train_config(check,base_init=False)
    configs={'plain':plain,'check':check,'bridge':bridge}
    signatures={name:(str(jax.tree.structure(c.model.inputs_spec())),str(jax.tree.structure(c.model.fake_obs())))
                for name,c in configs.items()}
    ckpt=ROOT/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000'
    print('Loading real FM checkpoint on CPU:',ckpt,flush=True)
    policy=policy_config.create_trained_policy(check,ckpt,sample_kwargs={'num_steps':10})
    from eae_serve import EaeAdapter
    adapter=EaeAdapter(policy,None,False)
    # Actual training observation, not zero placeholders. No simulator/GPU use.
    directory=ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'
    images=np.load(directory/'images.npy',mmap_mode='r')[0].copy()
    state=np.load(directory/'state.npy',mmap_mode='r')[0].copy()
    noise=np.random.default_rng(84).normal(size=(50,32)).astype(np.float32)
    language='grasp the hammer with the right arm'
    print('Native CPU service inference',flush=True)
    before=adapter.predict_action(images,state,language,noise=noise)['actions']
    from craft_model_20261031 import install_observation_adapter
    from craft_data_20261031 import install_data_adapter
    install_observation_adapter();install_data_adapter()
    for name,c in configs.items():
        now=(str(jax.tree.structure(c.model.inputs_spec())),str(jax.tree.structure(c.model.fake_obs())))
        assert now==signatures[name],name
    print('Post-adapter CPU service inference',flush=True)
    after=adapter.predict_action(images,state,language,noise=noise)['actions']
    np.testing.assert_array_equal(before,after)
    assert np.isfinite(after).all()
    np.save(HERE/'LEGACY_ACTIONS.npy',after)
    return dict(status='PASS',contract=7,checkpoint=str(ckpt),shape=list(after.shape),max_abs_diff=float(np.max(abs(before-after))),
                action_sha256=hashlib.sha256(after.tobytes()).hexdigest(),pytree_signatures=signatures)


if __name__=='__main__':
    try:result=run()
    except Exception:
        result=dict(status='FAIL',error=traceback.format_exc());print(result['error'],flush=True)
    with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2)
    raise SystemExit(result['status']!='PASS')
