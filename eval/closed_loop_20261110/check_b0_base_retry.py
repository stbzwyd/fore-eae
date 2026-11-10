"""CPU-only B0 routing and one-retry lifecycle checks; no checkpoint load."""
import importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/closed_loop_20261110';O=W/'B0_BASE_REPAIR';O.mkdir(exist_ok=True)
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 launch=module('b0route',H/'launch_job.py');retry=module('b0retry',H/'b0_retry_20261110.py');jobs=json.loads((W/'MANIFEST.json').read_text())['jobs'];checked=[];plans=[]
 for j in jobs:
  d=json.loads(Path(j['descriptor']).read_text());fixed=launch.effective_job(d);changes={k for k in fixed if fixed[k]!=d[k]}
  assert changes==({'variant'} if j['model']=='B0' else set())
  if j['model']=='B0':
   assert d['variant']=='check' and fixed['variant']=='base'
   plan=json.loads(subprocess.check_output([sys.executable,'-B',str(H/'launch_job.py'),'--job',j['descriptor'],'--gpu','3','--plan'],text=True));assert plan['effective_variant']=='base' and plan['source'].endswith('hard_pool_20261105/launch.py') and not plan['gpu_started'];plans.append(plan)
  checked.append(j['name'])
 class Common:
  @staticmethod
  def read(p):
   p=Path(p);return json.loads(p.read_text()) if p.exists() else {}
  @staticmethod
  def atomic(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
  @staticmethod
  def utc():return 'CPU_TEST'
 with tempfile.TemporaryDirectory(prefix='cpu_',dir=O) as temp:
  root=Path(temp);j=next(x for x in jobs if x['model']=='B0');j=dict(j,summary=str(root/'summary.json'));d=root/'jobs'/j['name'];Common.atomic(d/'B0_BASE_TECHNICAL_RETRY.json',dict(job=j['name'],checkpoint=j['checkpoint'],retry_attempt=1,new_variant='base'))
  prior=dict(returncode=1);Common.atomic(d/'attempt0/EXIT.json',prior)
  state=retry.refresh(j,root,Common,'a100-2',lambda _:True,lambda _:{'status':'unexpected'});assert state['status']=='PENDING' and state['attempt']==1
  Common.atomic(d/'attempt1/EXIT.json',{'returncode':1});final=retry.refresh(j,root,Common,'a100-2',lambda _:True,lambda _:{});assert final['status']=='FAILED' and final['attempt']==1
  assert retry.refresh(j,root,Common,'a100-2',lambda _:True,lambda _:None)==final and Common.read(d/'attempt0/EXIT.json')==prior
 receipt=dict(status='PASS',checks=['only_B0_variant_changes_for_all36_jobs','B0_base_routes_to_original_plain_launcher','one_retry_only_and_attempt0_retained'],plans=plans,checked_jobs=len(checked),gpu_started=False)
 (O/'CPU_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
