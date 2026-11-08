"""Shared-output adapter over mature EAE workers; no source files are changed."""
import argparse,fcntl,hashlib,json,os,socket,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];EV=E/'eval';sys.path[:0]=[str(EV),str(EV/'craft_h20_20261101')]

def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args();job=json.loads(a.job.read_text());out=Path(job['out']).resolve();host=socket.gethostname()
 if a.plan:print(json.dumps({'status':'PLAN','job':str(a.job),'output':str(out),'gpu':a.gpu,'gpu_started':False}));return
 allowed={'deepx-a100-40g-1','deepx-a100-40g-2','deepx-a100-40g-3','dsw-256308-895bf55d5-cv7pl','dsw-256309-594799c9bb-hrf9t','dsw-256310-866b558db4-kvnfm','dsw-256313-7c5577578f-l44qk'}
 if host not in allowed:raise ValueError('Host not in authorized A100-3/H20-3/4 set: '+host)
 if host.startswith('dsw-') and not str(out).startswith(('/data/yandong_claude_xfer/fore_eae/','/data/yandong.wang/workspace/fore/h20_shared_20261104/')):raise ValueError('H20 output must be on approved shared /data root')
 locks=[]
 inherited=[int(x)for x in os.environ.get('SCALE_EVAL_LOCK_FDS','').split(',')if x]
 if inherited:
  for fd in inherited:os.fstat(fd);locks.append(os.fdopen(os.dup(fd),'a'))
 else:
  for d in [E/'validation',E/'validation/recovery_20261026']:
   d.mkdir(exist_ok=True,parents=True);f=(d/f'gpu{a.gpu}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True);row=next(x.split(',')for x in rows.splitlines()if int(x.split(',')[0])==a.gpu);apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 if int(row[2])>256 or any(x.split(',')[0].strip()==row[1].strip()for x in apps.splitlines()):raise RuntimeError('GPU occupied; no process stopped')
 ck=Path(job['checkpoint']);assert (ck/'params/_METADATA').is_file() and (ck/'assets').is_dir()
 import eae_launch
 if job['kind']=='e0':
  import step_artifacts
  from e0_fixed_panel_contract_20261031 import load_panel,copy_strict
  binding=job['expert_panel'];load_panel(binding,job['tasks'],job['episodes']);step_artifacts.copy_experts=lambda source,destination,tasks,episodes:copy_strict(binding,destination,tasks,episodes)
 # EAE keeps output relative to HERE. A per-job view redirects only paths;
 # the actual immutable source files remain at EV and worker spec carries out.
 view=out.parent.parent/'.launch_views'/job['name'];view.mkdir(parents=True,exist_ok=True)
 dest=view/'results'
 if not dest.exists():dest.symlink_to(out.parent,target_is_directory=True)
 assert (view/'results'/job['name']).resolve()==out
 scripts={'eae_run.py':EV/'eae_run.py','step_eval.py':EV/'step_eval.py'}
 scripts['eae_serve.py']=(E/'training/scaleup_20261104/serve_scale.py') if job['service']=='scale' else EV/'craft_h20_20261101'/('serve_craft_isolated.py' if job['service']=='craft' else 'serve_fm_isolated.py')
 if job['service']=='pilot':scripts['eae_serve.py']=E/'training/small_pilots_20261105/serve.py'
 for name,source in scripts.items():
  target=view/name
  if target.exists():assert target.resolve()==source.resolve()
  else:target.symlink_to(source)
 eae_launch.HERE=view
 clean=eae_launch.clean_environment;eae_launch.clean_environment=lambda:dict(clean(),OMP_NUM_THREADS='8',PYTHONPATH=str(EV/'craft_h20_20261101')+os.pathsep+str(EV)+os.pathsep+os.environ.get('PYTHONPATH',''))
 sim=eae_launch.sim_environment
 if host.startswith('dsw-'):eae_launch.sim_environment=lambda env,gpu:dict(sim(env,gpu),VK_ICD_FILENAMES='/etc/vulkan/icd.d/nvidia_icd.json')
 class Proxy:
  def __getattr__(self,key):return getattr(subprocess,key)
  def Popen(self,argv,*args,**kw):
   argv=list(argv)
   if str(view/'eae_serve.py') in argv and job['service']=='scale':argv+=['--interface',job['interface']]
   if str(view/'eae_serve.py') in argv and job['service']=='pilot':argv+=['--arm','m2']
   kw['pass_fds']=tuple(f.fileno()for f in locks);return subprocess.Popen(argv,*args,**kw)
 eae_launch.subprocess=Proxy()
 out.mkdir(parents=True,exist_ok=True);receipt=out/'SCALE_LAUNCH.json';value=dict(job=job,job_sha256=hashlib.sha256(a.job.read_bytes()).hexdigest(),hostname=host,gpu=a.gpu,source_paths={k:str(v)for k,v in scripts.items()},shared_output=str(out),source_workers_modified=False)
 if not receipt.exists():receipt.write_text(json.dumps(value,indent=2)+'\n')
 argv=['--name',job['name'],'--checkpoint',job['checkpoint'],'--variant',job.get('variant','check'),'--arm','step' if job['kind']=='e0' else 'fixed','--execute','25','--tasks',','.join(job['tasks']),'--episodes',','.join(map(str,job['episodes'])),'--gpus',str(a.gpu),'--sims-per-gpu','1','--replicate',str(job['replicate']),'--port-base',str(job['port_base']),'--max-retries','0','--scene-panel',job['scene_panel']]
 if job['kind']=='e0':argv+=['--expert-source',job['expert_panel']['root']]
 if job.get('conditions'):argv+=['--conditions',','.join(job['conditions'])]
 sys.argv=[str(EV/'eae_launch.py'),*argv];return eae_launch.main()
if __name__=='__main__':main()
