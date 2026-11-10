"""Route approved closure jobs through existing immutable evaluation workers."""
import argparse,hashlib,json,runpy,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def effective_job(d):
 value=dict(d)
 if d.get('model')=='B0':
  assert d['service']=='plain' and d['closure_panel'] in ('core160','held160')
  value['variant']='base'
 return value
def frozen_write(path,value):
 text=json.dumps(value,indent=2)+'\n'
 if path.exists():assert path.read_text()==text,'Runtime override changed'
 else:path.write_text(text)
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args();original=json.loads(a.job.read_text());d=effective_job(original)
 if d['closure_panel']=='blank80':source=E/'eval/blank_pcs_20261106/launch.py';args=['--gpus',str(a.gpu)]
 elif d['service']=='plain':source=E/'eval/hard_pool_20261105/launch.py';args=['--gpus',str(a.gpu),'--sims-per-gpu','1']
 else:source=E/'eval/coverage_20261109/launch_job.py';args=['--gpu',str(a.gpu)]
 if a.plan:print(json.dumps(dict(source=str(source),job=str(a.job),effective_variant=d['variant'],override_model='B0' if d!=original else None,gpu_started=False)));return
 runtime=a.job
 if d!=original:
  runtime=a.job.with_name('B0_BASE_RUNTIME.json');frozen_write(runtime,d)
  frozen=E/'validation/closed_loop_20261110/descriptors'/(d['name']+'.json')
  frozen_write(a.job.with_name('B0_BASE_OVERRIDE.json'),dict(reason='B0 checkpoint has no ck_query/ck_out; base service config required',
   changes={'variant':{'from':original['variant'],'to':'base'}},source=str(a.job),source_sha256=hashlib.sha256(a.job.read_bytes()).hexdigest(),
   immutable_descriptor=str(frozen),immutable_descriptor_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
   runtime=str(runtime),runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest()))
 sys.path.insert(0,str(source.parent));sys.argv=[str(source),'--job',str(runtime),*args];runpy.run_path(str(source),run_name='__main__')
if __name__=='__main__':main()
