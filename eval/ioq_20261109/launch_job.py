"""Keep frozen rollout workers; route only IOQ's policy service."""
import argparse,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2]
SERVICE=E/'training/textquery_20261109/serve.py'
def route(argv,job):
 a=list(map(str,argv))
 if job['service']!='ioq':return a
 found=[i for i,x in enumerate(a) if Path(x).name=='eae_serve.py' or x==str(E/'eval/hard_pool_20261105/serve.py')]
 if not found:return a
 a[found[0]]=str(SERVICE)
 for flag in ('--hard-service','--interface','--queries'):
  if flag in a:
   i=a.index(flag);del a[i:i+2]
 return a

def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args();job=json.loads(a.job.read_text())
 if job.get('held8_locked'):raise ValueError('held8 final report is locked, not a selection job')
 if job['ioq_panel']=='held8':
  from final_gate_20261110 import validate_final_job
  validate_final_job(job)
 step=job['ioq_panel'] in ('added8','held8');source=E/('validation/scaleup_20261104/launch_eval.py' if step else 'eval/hard_pool_20261105/launch.py')
 if a.plan:print(json.dumps(dict(source=str(source),service=str(SERVICE) if job['service']=='ioq' else job['service'],gpu_started=False)));return
 spec=importlib.util.spec_from_file_location('ioq_frozen_eval',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 runtime=dict(job)
 if job['service']=='ioq':runtime['service']='scale' if step else 'craft'
 out=Path(job['out']);out.mkdir(parents=True,exist_ok=True);path=out/f'IOQ_EXECUTION_{job["port_base"]}.json'
 if not path.exists():path.write_text(json.dumps(runtime,indent=2)+'\n')
 elif json.loads(path.read_text())!=runtime:raise ValueError('Existing runtime descriptor changed')
 class Proxy:
  def __getattr__(self,k):return getattr(subprocess,k)
  def Popen(self,argv,*args,**kwargs):
   routed=route(argv,job)
   if routed!=list(map(str,argv)):
    receipt=out/f'IOQ_SERVICE_{job["port_base"]}.json';receipt.write_text(json.dumps(dict(command=routed,service_sha256=hashlib.sha256(SERVICE.read_bytes()).hexdigest(),purpose=job['purpose']),indent=2)+'\n')
   return subprocess.Popen(routed,*args,**kwargs)
 module.subprocess=Proxy();sys.argv=[str(source),'--job',str(path),*(['--gpu',str(a.gpu)] if step else ['--gpus',str(a.gpu),'--sims-per-gpu','1'])];return module.main()
if __name__=='__main__':main()
