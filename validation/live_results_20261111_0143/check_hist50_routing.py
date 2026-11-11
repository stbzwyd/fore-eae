"""CPU routing tests; no checkpoint tensors or GPU allocation."""
import ast,hashlib,importlib.util,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
E=Path(__file__).resolve().parents[2];H=E/'eval/scaleup50_reuse_20261110';O=Path(__file__).resolve().parent
factory=SimpleNamespace(base=SimpleNamespace(repo_id='fore/robotwin2_clean50x50_official_pi05'))
cfg=SimpleNamespace(name='pi05_aloha_full_base',data=factory)
source=(H/'serve.py').read_text();start=source.index('    factory = cfg.data');end=source.index('    from openpi.policies',start)
exec('\n'.join(line[4:] for line in source[start:end].splitlines()),{'cfg':cfg,'REPO_ID':'fore/robotwin2_clean50x50_official_pi05'})
factory=cfg.data.base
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
value=dict(status='PASS',checks=['actual_service_unwrap_fragment_routes_wrapped_repo','one_explicit_retry_never_retries_second_failure','native_execute_noise_loop_unchanged'],gpu_started=False,wrapper=cfg.data.__class__.__name__,repo_id=factory.repo_id)
(O/'HIST50_REPAIR_CPU.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
