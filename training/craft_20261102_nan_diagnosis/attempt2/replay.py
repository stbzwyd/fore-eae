"""Two real-data CPU-optimizer updates with fully isolated A100 OpenPI sources.

This is a same-recipe diagnostic, not a bitwise historical replay: the upstream
data adapters use unseeded default_rng() and the failed run saved no batches.
"""
import os
os.environ.update(JAX_PLATFORMS='cuda,cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
    XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform')
from pathlib import Path
import sys,importlib.util,json,hashlib,pickle,datetime,traceback,socket,dataclasses
HERE=Path(__file__).resolve().parent;DATA=HERE.parent;ROOT=DATA.parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def main():
    manifest=json.loads((HERE/'OPENPI_SOURCE_SHA.json').read_text())
    for relative,want in manifest['files'].items():
        assert hashlib.sha256((HERE/'openpi_snapshot'/relative).read_bytes()).hexdigest()==want,relative
    sys.path.insert(0,str(ROOT/'training'))
    import eae_config
    eae_config.POLICY=HERE/'openpi_snapshot'
    eae_config.prepare_imports()
    launcher=load('nan_diag_obj14_launcher',ROOT/'training/craft_20261101_objective_fix/launch.py')
    original=launcher.build_launcher(False)
    cfg=original.configure('full',smoke=20)
    import openpi.models.pi0 as pi0
    import openpi.models.pi0_config as pi0_config
    assert cfg.model.ck_pc_sg_true is True
    assert Path(pi0.__file__).is_relative_to(HERE/'openpi_snapshot')
    assert Path(pi0_config.__file__).is_relative_to(HERE/'openpi_snapshot')
    if '--check-config' in sys.argv:
        print(json.dumps(dict(status='CONFIG_READY',pi0=pi0.__file__,pi0_config=pi0_config.__file__,
            model=repr(cfg.model),batch=cfg.batch_size,seed=cfg.seed,optimizer=repr(cfg.optimizer),schedule=repr(cfg.lr_schedule))),flush=True)
        return
    if os.environ.get('CRAFT_DIAG_APPROVED_EMPTY_GPU')!='1':raise RuntimeError('Empty GPU must be checked by runner')
    receipt=json.loads((DATA/'BATCH_EXPORT.json').read_text())
    for row in receipt['batch_receipts']:
        p=DATA/'batches'/Path(row['path']).name
        assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    original.install_observation_adapter()
    trainer=load('nan_diag_native_trainer',HERE/'openpi_snapshot/scripts/train.py')
    import jax
    from openpi.training import sharding
    sys.path.insert(0,str(DATA))
    import probe_qualified
    from single_update_probe import ProbedSingleGpuStep
    step_class=probe_qualified.QualifiedStep
    mesh=sharding.make_mesh(1)
    assert jax.device_count()==1
    train_rng,init_rng=jax.random.split(jax.random.key(cfg.seed))
    print('Restore original B0; initialize unchanged full3B model from isolated A100 sources',flush=True)
    state,_=trainer.init_train_state(cfg,init_rng,mesh,resume=False)
    jax.block_until_ready(state)
    directory=HERE/'updates';directory.mkdir(exist_ok=False)
    os.environ['CRAFT_SINGLE_UPDATE_PROBE_DIR']=str(directory)
    stepper=step_class(cfg)
    rows=[]
    for i,row in enumerate(receipt['batch_receipts']):
        with (DATA/'batches'/Path(row['path']).name).open('rb') as f:batch=pickle.load(f)
        batch=jax.device_put(batch,jax.devices('gpu')[0])
        with sharding.set_mesh(mesh):state,metrics=stepper(train_rng,state,batch)
        rows.append(dict(step=i+1,metrics={k:float(v) for k,v in jax.device_get(metrics).items()}))
        print(json.dumps(rows[-1]),flush=True)
    result=dict(status='TWO_UPDATES_FINITE',machine=socket.gethostname(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        rows=rows,scope='Full3B/same recipe and captured current real batches, not exact historical batches. Original host optimizer plus finite stats synchronization.')
    (HERE/'H20_REPLAY_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except BaseException:
        error=dict(status='REPLAY_FAILED',machine=socket.gethostname(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),traceback=traceback.format_exc())
        (HERE/'H20_REPLAY_FAILED.json').write_text(json.dumps(error,indent=2)+'\n')
        raise
