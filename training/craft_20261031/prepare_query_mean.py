"""Derive query initialization from B0 embeddings on CPU, with provenance."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
import hashlib
import json
from pathlib import Path
import numpy as np
import launch
from openpi.models import model
from flax import traverse_util


def main():
    print('Loading B0 embedding table on CPU',flush=True)
    params=model.restore_params(str(launch.B0),restore_type=np.ndarray)
    flat=traverse_util.flatten_dict(params,sep='/')
    name=next(k for k in flat if k.endswith('embedder/input_embedding'))
    table=flat[name];mean=np.zeros(table.shape[1],np.float64)
    for start in range(0,len(table),4096):mean+=table[start:start+4096].astype(np.float64).sum(axis=0)
    mean=(mean/len(table)).astype(np.float32)
    target=launch.HERE/'query_init_mean.npy'
    if target.exists():np.testing.assert_array_equal(np.load(target),mean)
    else:
        with target.open('xb') as f:np.save(f,mean)
    proof=dict(status='PASS',checkpoint=str(launch.B0),embedding_key=name,embedding_shape=list(table.shape),
               mean_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
               checkpoint_metadata_sha256=hashlib.sha256((launch.B0/'_METADATA').read_bytes()).hexdigest())
    with (launch.HERE/'QUERY_INIT.json').open('x') as f:json.dump(proof,f,indent=2)
    print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
