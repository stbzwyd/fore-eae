"""Opt-in H20 two-step reproduction of the failed single-GPU CPU update.

Consumes two SHA-verified CPU-exported real batches. No dataset training, no
checkpoint publication, and no automatic repeat. Requires an empty GPU selected
by the caller. Paths are resolved inside the existing A100 mount namespace.
"""
import os
os.environ.update(JAX_PLATFORMS='cuda,cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
    XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform')
from pathlib import Path
import sys,importlib.util,json,hashlib,pickle,datetime,traceback,socket
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def main():
    if not os.environ.get('CRAFT_DIAG_APPROVED_EMPTY_GPU')=='1':
        raise RuntimeError('Caller must verify and reserve the selected empty H20 GPU')
    receipt=json.loads((HERE/'BATCH_EXPORT.json').read_text())
    assert receipt['status']=='EXPORTED' and receipt['seed']==42 and receipt['batch_size']==8
    for row in receipt['batch_receipts']:
        p=HERE/'batches'/Path(row['path']).name
        assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    # H20 has an older PCC-only pi0 delta. Load the exact A100 source
    # under its normal module name in this process, leaving H20 files intact.
    sys.path.insert(0,str(ROOT/'training'))
    import eae_config
    eae_config.prepare_imports()
    load('openpi.models.pi0',HERE/'replica_pi0.py')
    launcher=load('nan_replay_obj14_launcher',ROOT/'training/craft_20261101_objective_fix/launch.py')
    original=launcher.build_launcher(False)
    cfg=original.configure('full',smoke=20)
    original.install_observation_adapter()
    trainer=load('nan_replay_native_trainer',ROOT/'code/pi05/scripts/train.py')
    import jax
    from openpi.training import sharding
    from single_update_probe import ProbedSingleGpuStep
    mesh=sharding.make_mesh(1)
    assert jax.device_count()==1
    train_rng,init_rng=jax.random.split(jax.random.key(cfg.seed))
    print('Restore original B0 and initialize identical full3B single-GPU state',flush=True)
    state,_=trainer.init_train_state(cfg,init_rng,mesh,resume=False)
    jax.block_until_ready(state)
    run=HERE/'h20_replay_attempt1';run.mkdir(exist_ok=False)
    os.environ['CRAFT_SINGLE_UPDATE_PROBE_DIR']=str(run)
    stepper=ProbedSingleGpuStep(cfg)
    rows=[]
    for i,row in enumerate(receipt['batch_receipts']):
        with (HERE/'batches'/Path(row['path']).name).open('rb') as f:batch=pickle.load(f)
        batch=jax.device_put(batch,jax.devices('gpu')[0])
        state,metrics=stepper(train_rng,state,batch)
        rows.append(dict(step=i+1,metrics={k:float(v) for k,v in jax.device_get(metrics).items()}))
        print(json.dumps(rows[-1]),flush=True)
    result=dict(status='TWO_UPDATES_FINITE',machine=socket.gethostname(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        rows=rows,scope='Full original3B/data/RNG objective and original host optimizer; CPU stats synchronization added. No training continuation or model evaluation.')
    (HERE/'H20_REPLAY_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except BaseException:
        error=dict(status='REPLAY_FAILED',machine=socket.gethostname(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),traceback=traceback.format_exc())
        (HERE/'H20_REPLAY_FAILED.json').write_text(json.dumps(error,indent=2)+'\n')
        raise
