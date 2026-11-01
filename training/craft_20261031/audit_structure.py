"""Actual 3B abstract construction and B0 initialization tree, CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import jax
import flax.nnx as nnx
from flax import traverse_util
import launch


def run():
    cfg=launch.configure('s1')
    print('Tracing actual 3B CRAFT constructor',flush=True)
    abstract=nnx.eval_shape(cfg.model.create,jax.random.key(0))
    reference=nnx.state(abstract).to_pure_dict()
    print('Loading B0 into actual CRAFT tree',flush=True)
    loaded=cfg.weight_loader.load(reference)
    expected=traverse_util.flatten_dict(reference,sep='/');flat=traverse_util.flatten_dict(loaded,sep='/')
    assert set(expected)==set(flat)
    for k,v in flat.items():assert v.shape==expected[k].shape,k
    for key in ['craft_skill','craft_state']:
        assert isinstance(flat[key],np.ndarray) and flat[key].shape==(32,2048)
        assert np.isfinite(flat[key]).all()
    shapes={k:list(flat[k].shape) for k in ['craft_skill','craft_state']}
    return dict(status='PASS',query_shapes=shapes,parameters=sum(int(np.prod(v.shape)) for v in expected.values()),
                leaves=len(flat),explicit_query_initialization=True,source_checkpoint=str(launch.B0))


if __name__=='__main__':
    try:r=run()
    except Exception:r=dict(status='FAIL',error=traceback.format_exc());print(r['error'],flush=True)
    with Path(sys.argv[1]).open('x') as f:json.dump(r,f,indent=2)
    raise SystemExit(r['status']!='PASS')
