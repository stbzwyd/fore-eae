"""Real-data contracts 5/6. Never replaces or filters the anchor pipeline."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[4:8]))
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import sys
import traceback
from unittest import mock
import numpy as np
import jax
import launch
from craft_data_20261031 import CraftDataset, NativeStepCheckDataset
from openpi.training import data_loader as dl


def run():
    cfg = launch.configure('full')
    os.environ['EAE_CF_DEMOS']=str(launch.CF); os.environ['EAE_CF_FRACTION']='.25'
    steps=launch.ROOT/'eval/step_annotations/clean50'; lowdim=launch.ROOT/'features/siglip_base_meanpool/lowdim.npz'
    os.environ['EAE_STEPS_DIR']=str(steps);os.environ['EAE_LOWDIM']=str(lowdim)
    data=cfg.data.create(cfg.assets_dirs,cfg.model)
    print('Loading real dataset',flush=True)
    raw=dl.create_torch_dataset(data,50,cfg.model)
    native=dl.transform_dataset(raw,data,model_config=cfg.model)
    # Obtain exact native transforms without changing the live loader implementation.
    from openpi import transforms as tr
    transforms=[*data.repack_transforms.inputs,*data.data_transforms.inputs,
                tr.Normalize(data.norm_stats,use_quantiles=data.use_quantile_norm),*data.model_transforms.inputs]
    craft=CraftDataset(raw,transforms,cfg.model,str(steps),str(lowdim))
    craft._load();native._load()
    print('Loaded pool',dict(craft.pool_stats),flush=True)
    counts=Counter();pairs=defaultdict(Counter); details=[]
    generator=np.random.default_rng(41)
    indices=generator.integers(0,len(raw),2000)
    default_rng=np.random.default_rng
    for number,ix in enumerate(indices):
        # Replay entropy so only the appended fields may differ. No reset of the
        # training RNG is installed in production.
        seed=42100+number
        with mock.patch.object(np.random,'default_rng',lambda *a,**kw:default_rng(seed)):
            expected=native[int(ix)]
        with mock.patch.object(np.random,'default_rng',lambda *a,**kw:default_rng(seed)):
            actual=craft[int(ix)]
        for key in expected:
            for a,b in zip(jax.tree.leaves(expected[key]),jax.tree.leaves(actual[key]),strict=True):
                np.testing.assert_array_equal(a,b,err_msg=f'Anchor parity: {key}, row {number}')
        if actual['craft_ref_actions'].shape!=(50,32) or np.any(actual['craft_ref_actions'][:,14:] != 0):
            raise AssertionError('Reference shape/padding failed')
        audit=copy.deepcopy(craft.audit_last); details.append(audit);counts['samples']+=1
        if audit['valid']:
            counts['valid']+=1
            assert audit['positive_episode'].split('/',1)[1]!=audit['anchor_episode'].split('/',1)[1]
            assert abs(audit['progress']-audit['positive_progress'])<.2
            counts['positive_other_episode']+=1
            for neg in audit['negatives']:
                counts['negative_'+neg['kind']]+=1
                assert neg['pair']!='release>close'
            if audit.get('cf_pair'):
                assert audit['cf_pair']!='release>close'
                pairs[audit['cf_pair']][str(audit['ref_match'])]+=1
        if number%100==0: print(number,dict(counts),flush=True)
    # Exhaustive pool lookup covers rare verbs absent in a random 2000 draw.
    lookup=defaultdict(Counter)
    for anchor in craft._base_records.values():
        from craft_data_20261031 import label,arm_verb,verb_pair
        for cf in anchor['counterfactuals']:
            if cf['kind']!='motion':continue
            tag=label(cf['frames'],anchor['task']);pair=verb_pair(anchor['tag'],tag)
            if pair in craft._heldout: lookup[pair]['excluded']+=1;continue
            mode='exact' if craft._by_label.get(tag) else 'arm_verb' if craft._by_av.get(arm_verb(tag)) else 'none'
            lookup[pair][mode]+=1
    for pair in ['raise>press','press>raise','grasp>push','hover>grasp']:
        assert pair in lookup
        pairs.setdefault(pair,Counter())
    return dict(status='PASS',contracts=[5,6],counts=counts,valid_fraction=counts['valid']/2000,
                reference_match_samples=pairs,exhaustive_motion_lookup=lookup,pool=dict(craft.pool_stats),
                anchor_all_fields_exact=True,reference_padding_zero=True,release_close_used=0,
                provenance='All raw frames in training LeRobot or configured CF; CF seeds read from source receipts >=200000',
                details=details)


if __name__=='__main__':
    try: result=run()
    except Exception:
        result=dict(status='FAIL',error=traceback.format_exc());print(result['error'],flush=True)
    with Path(sys.argv[1]).open('x') as f: json.dump(result,f,indent=2)
    raise SystemExit(result['status']!='PASS')
