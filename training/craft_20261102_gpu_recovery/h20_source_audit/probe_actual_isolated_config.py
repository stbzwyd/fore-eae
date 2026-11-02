from pathlib import Path
import sys,os,ast,json,hashlib,types,datetime,traceback
os.environ['JAX_PLATFORMS']='cpu'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');H=E/'eval/craft_h20_20261101'
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_used':False,'weights_loaded':False,'scope':'actual isolated_boot configuration path; serving endpoint replaced by a configuration-only probe'}
try:
 package=json.loads((E/'transfers/craft_20261101/PACKAGE_SHA.json').read_text())
 mismatches=[]
 for name,digest in package.items():
  p=E/name
  if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:mismatches.append(name)
 out['package_files']=len(package);out['package_mismatches']=mismatches
 assert not mismatches,mismatches
 frozen=H/'openpi_snapshot';manifest=json.loads((frozen/'SOURCE_SHA.json').read_text())
 out['snapshot_files']=len(manifest)
 sys.path.insert(0,str(H))
 stub=types.ModuleType('eae_serve')
 def probe():
  import eae_config,craft_model_20261031
  from openpi.models import pi0,pi0_config
  native,cfg=eae_config.build_config(variant='check',exp_name='craft_config_readonly_audit',stage='B',steps=50)
  accesses=sorted({n.attr for c in ast.parse(Path(pi0.__file__).read_text()).body if isinstance(c,ast.ClassDef) and c.name=='Pi0' for f in c.body if isinstance(f,ast.FunctionDef) and f.name=='__init__' for n in ast.walk(f) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='config'})
  missing=[a for a in accesses if not hasattr(cfg.model,a)]
  out.update(status='PASS' if not missing else 'FAIL',actual_pi0=pi0.__file__,actual_pi0_config=pi0_config.__file__,actual_craft=craft_model_20261031.__file__,model_class=type(cfg.model).__name__,base_config_accesses=accesses,missing_config_attributes=missing,ck_pc_sg_true=cfg.model.ck_pc_sg_true,ck_pc_w=cfg.model.ck_pc_w,craft_fm_only=cfg.model.craft_fm_only)
  assert Path(pi0.__file__).is_relative_to(frozen)
  assert Path(pi0_config.__file__).is_relative_to(frozen)
  assert not missing
  obs,actions=cfg.model.inputs_spec(batch_size=1)
  out['action_spec']=list(actions.shape);out['skill_queries']=cfg.model.craft_skill_queries;out['state_queries']=cfg.model.craft_state_queries
 stub.main=probe;sys.modules['eae_serve']=stub
 import isolated_boot
 isolated_boot.run(True)
except Exception:out.update(status='FAIL',traceback=traceback.format_exc())
print(json.dumps(out),flush=True)
