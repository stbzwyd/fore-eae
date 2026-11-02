"""CPU-only export of the first two original seed42 single-smoke batches."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
if hasattr(os,'sched_getaffinity'):
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[16:24] or allowed[:8]))
from pathlib import Path
import sys, json, hashlib, pickle, datetime, logging, importlib.util
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def main():
    logging.basicConfig(level=logging.INFO)
    source=ROOT/'training/craft_20261101_objective_fix/launch.py'
    spec=importlib.util.spec_from_file_location('batch_export_original_launcher',source)
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    launcher.verify()
    original=launcher.build_launcher(False)
    cfg=original.configure('full',smoke=20)
    original.install_observation_adapter();original.install_data_adapter()
    for name in list(os.environ):
        if name.startswith('EAE_CF_'):os.environ.pop(name)
    os.environ.update(EAE_CF_DEMOS=str(original.CF),EAE_CF_FRACTION='.25',
        EAE_STEPS_DIR=str(ROOT/'eval/step_annotations/clean50'),
        EAE_LOWDIM=str(ROOT/'features/siglip_base_meanpool/lowdim.npz'))
    original.eae_config.install_loader_compatibility()
    import jax
    import numpy as np
    from openpi.training import data_loader,sharding
    mesh=sharding.make_mesh(1)
    ds=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    print('Load unchanged seed42 batch8 shuffle=True num_workers=8 on CPU',flush=True)
    loader=data_loader.create_data_loader(cfg,sharding=ds,num_workers=cfg.num_workers,shuffle=True)
    it=iter(loader); rows=[]
    out=HERE/'batches';out.mkdir(exist_ok=True)
    for i in range(2):
        batch=next(it)
        host=jax.tree.map(lambda x:np.asarray(jax.device_get(x)),batch)
        path=out/f'batch_{i}.pkl'
        with path.open('xb') as f:pickle.dump(host,f,protocol=5)
        shapes=[dict(path=jax.tree_util.keystr(k),shape=list(v.shape),dtype=str(v.dtype))
            for k,v in jax.tree_util.tree_flatten_with_path(host)[0]]
        rows.append(dict(index=i,path=str(path),bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),leaves=shapes))
        print(json.dumps(dict(index=i,bytes=path.stat().st_size,sha256=rows[-1]['sha256'])),flush=True)
    report=dict(status='EXPORTED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        seed=cfg.seed,batch_size=cfg.batch_size,num_workers=cfg.num_workers,shuffle=True,
        loader_backend='CPU single JAX device; same original sample and worker seeding config',
        source_cpu_acceptance_sha256=hashlib.sha256((source.parent/'CPU_ACCEPTANCE.json').read_bytes()).hexdigest(),
        batch_receipts=rows,
        limitation='Original failed run did not serialize batches; recipe/order reconstruction is matched but historical bytes cannot be independently hash-compared.')
    (HERE/'BATCH_EXPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='batch_receipts'}),flush=True)

if __name__=='__main__':main()
