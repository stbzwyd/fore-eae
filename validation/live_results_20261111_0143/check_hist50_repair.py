"""CPU routing tests; no checkpoint tensors or GPU allocation."""
import ast,hashlib,importlib.util,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
E=Path(__file__).resolve().parents[2];H=E/'eval/scaleup50_reuse_20261110';O=Path(__file__).resolve().parent
sys.path.insert(0,str(E/'training'));import eae_config
eae_config.prepare_imports();sys.path.insert(0,str(E/'training/scaleup_20261104'));import serve_scale
serve_scale.install('raw_prefix');_,cfg=eae_config.build_config(variant='check',exp_name='historical50_cpu')
factory=cfg.data
while not hasattr(factory,'repo_id') and hasattr(factory,'base'):factory=factory.base
assert cfg.name=='pi05_aloha_full_base' and factory.repo_id=='fore/robotwin2_clean50x50_official_pi05'
assert cfg.data.__class__.__name__=='CraftDataFactory'
s=importlib.util.spec_from_file_location('retry',H/'technical_retry_20261111.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def read(p):
 p=Path(p);return json.loads(p.read_text()) if p.exists() else {}
def atomic(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
c=SimpleNamespace(read=read,atomic=atomic,utc=lambda:'test',command_alive=lambda _:True)
with tempfile.TemporaryDirectory(dir=O) as folder:
 root=Path(folder);j={'name':'fake','model':'expanded_plain','task':'adjust_bottle','checkpoint':'exact','summary':str(root/'summary.json')};d=root/'jobs/fake';d.mkdir(parents=True)
 prior=lambda _:dict(status='ORIGINAL')
 assert m.refresh(j,root,c,'a100-1',lambda _:True,prior)['status']=='ORIGINAL'
 atomic(d/'DATA_FACTORY_TECHNICAL_RETRY.json',dict(job='fake',retry_attempt=1,checkpoint='exact'))
 assert m.refresh(j,root,c,'a100-1',lambda _:True,prior)['attempt']==1
 atomic(d/'attempt1/EXIT.json',dict(returncode=1))
 assert m.refresh(j,root,c,'a100-1',lambda _:True,prior)['status']=='FAILED'
 assert m.refresh(j,root,c,'a100-1',lambda _:True,prior)['attempt']==1
for f in H.glob('*.py'):ast.parse(f.read_text())
old=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/run_official.py'
a=old.read_text();b=(H/'worker.py').read_text();start='                    images=[np.asarray';end="                atomic(out/'result.json',row)"
assert a[a.index(start):a.index(end)]==b[b.index(start):b.index(end)]
value=dict(status='PASS',checks=['real_expanded_config_wrapped_repository_resolves','one_explicit_retry_never_retries_second_failure','native_execute_noise_loop_unchanged'],gpu_started=False,wrapper=cfg.data.__class__.__name__,repo_id=factory.repo_id)
(O/'HIST50_REAL_CONFIG_CPU.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
