"""Local P/bottleneck/FM batch; mature fixed-panel evaluation remains unchanged."""
import argparse,fcntl,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EVAL=ROOT/'eval';sys.path.insert(0,str(EVAL))
sys.path.insert(0,str(EVAL/'a100_eval_20261030'));sys.path.insert(0,str(EVAL/'gpu_pool_20261104'))
import admission
SERVERS={'plain':EVAL/'craft_h20_20261101/serve_fm_isolated.py','craft':EVAL/'craft_h20_20261101/serve_craft_isolated.py','pilot':HERE/'serve_p.py'}
def ticks(pid):
 try:return int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19])
 except OSError:return None
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',type=int,default=1);a=p.parse_args();job=json.loads(a.job.read_text());gpus=[int(x) for x in a.gpus.split(',')];locks=[];owned={}
 if socket.gethostname()!='deepx-a100-40g-3' or not set(gpus)<=set(range(8)):raise ValueError('A100-3 idle GPUs0–7; authorized local pilot evaluation')
 while True:
  window=admission.decision()
  if not window['allowed']:
   (a.job.parent/'WAIT_NIGHT_WINDOW.json').write_text(json.dumps(window,ensure_ascii=False)+'\n');time.sleep(20);continue
  try:
   for gpu in gpus:

    for directory in [ROOT/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(), ROOT/'validation/recovery_20261026']:
     directory.mkdir(exist_ok=True,parents=True);f=(directory/('gpu'+str(gpu)+'.lock')).open('a');locks.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   for f in locks:f.close()
   locks=[];time.sleep(20);continue
  if admission.allow_new_work():break
  for f in locks:f.close()
  locks=[]
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20);rows={int(x.split(',')[0]):[v.strip() for v in x.split(',')] for x in raw.splitlines()};selected={rows[i][1] for i in gpus};apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
 if any(x.split(',')[-1].strip() in selected for x in apps.splitlines() if x.strip()):raise ValueError('Selected GPU already has compute process; no signal')
 if any(int(rows[i][2])<70000 or int(rows[i][3])>256 for i in gpus):raise ValueError('Expected real80GB idle cards; no oversubscription')
 required=['params/_METADATA'] if job.get('checkpoint_layout')=='params_assets_verified' else ['_CHECKPOINT_METADATA','params/_METADATA']
 for path in required:
  if not (Path(job['checkpoint'])/path).is_file():raise ValueError('Missing completed source checkpoint metadata')
 if job.get('checkpoint_layout')=='params_assets_verified':
  if not (Path(job['checkpoint'])/'assets').is_dir() or len(job.get('checkpoint_evidence',[]))<2:raise ValueError('Interpolated checkpoint needs assets, manifest SHA and service acceptance SHA')
 if job['kind']=='e0':
  from e0_fixed_panel_contract_20261031 import load_panel
  load_panel(job['expert_panel'],job['tasks'],job['episodes'])
 for proof in job.get('checkpoint_evidence',[]):
  if hashlib.sha256(Path(proof['path']).read_bytes()).hexdigest()!=proof['sha256']:raise ValueError('Completed checkpoint evidence changed')
 if job['service']=='bridgepos':
  from round2_eval_launch_20261029 import server_ready
  if not server_ready('bridgepos'):raise ValueError('Frozen bridge position server not READY')
 out=Path(job['out']);out.mkdir(exist_ok=True,parents=True);receipt=out/'BATCH_LAUNCH.json';meta=dict(batch_id=job['batch_id'],machine='a100-3',hostname=socket.gethostname(),job=job,gpus=gpus,sims_per_gpu=a.sims_per_gpu,selected_gpu_rows={i:rows[i] for i in gpus},compute_apps_before=apps,OMP_NUM_THREADS='8',job_sha256=hashlib.sha256(a.job.read_bytes()).hexdigest(),worker_unchanged=True,noise_replicate=job['replicate'],started_epoch=time.time(),pid=os.getpid(),start_ticks=ticks(os.getpid()))
 if receipt.exists() and job.get('resume_existing_output'):
  previous=json.loads(receipt.read_text())
  for key in ('name','checkpoint','kind','replicate','tasks','episodes'):
   if previous['job'][key]!=job[key]:raise ValueError('Resume changed evaluation protocol: '+key)
  receipt=out/('BATCH_GPU_REALLOCATION_'+str(time.time_ns())+'.json')
 with receipt.open('x') as f:json.dump(meta,f,indent=2)
 import eae_launch
 if job['kind']=='e0':
  import step_artifacts
  from e0_fixed_panel_contract_20261031 import copy_strict
  binding=job['expert_panel']
  with (out/'EXPERT_PANEL_BINDING.json').open('x') as f:json.dump(binding,f,indent=2)
  def strict_copy(source,destination,tasks,episodes):
   if Path(source).resolve()!=Path(binding['root']).resolve():raise ValueError('Unexpected expert source')
   return copy_strict(binding,destination,tasks,episodes)
  step_artifacts.copy_experts=strict_copy
 clean=eae_launch.clean_environment
 eae_launch.clean_environment=lambda:dict(clean(),OMP_NUM_THREADS='8')
 class Proxy:
  def __getattr__(self,name):return getattr(subprocess,name)
  def Popen(self,argv,*args,**kw):
   argv=list(argv)
   if str(EVAL/'eae_serve.py') in argv:
    argv[argv.index(str(EVAL/'eae_serve.py'))]=str(SERVERS[job['service']])
    if job['service']=='cfg':argv+=['--guidance-scale',str(job['guidance_scale'])]
   if job['kind']=='e0':argv=[str(EVAL/'a100_eval_20261030/step_eval_fixed_panel_20261031.py') if str(x)==str(EVAL/'step_eval.py') else x for x in argv]
   kw['pass_fds']=tuple(f.fileno() for f in locks);child=subprocess.Popen(argv,*args,**kw);owned[child.pid]=ticks(child.pid);return child
 class OsProxy:
  def __getattr__(self,name):return getattr(os,name)
  def killpg(self,pid,sig):
   # Mature cleanup supplies each directly owned child PID. Signal only that
   # exact born process, never an unknown process group or a name pattern.
   if pid not in owned or owned[pid] is None or ticks(pid)!=owned[pid]:return
   try:os.kill(pid,sig)
   except ProcessLookupError:pass
 eae_launch.subprocess=Proxy();eae_launch.os=OsProxy()
 args=['--name',job['name'],'--checkpoint',job['checkpoint'],'--variant','check','--arm','step' if job['kind']=='e0' else 'fixed','--execute','25','--tasks',','.join(job['tasks']),'--episodes',','.join(map(str,job['episodes'])),'--gpus',a.gpus,'--sims-per-gpu',str(a.sims_per_gpu),'--replicate',str(job['replicate']),'--port-base',str(job['port_base']),'--max-retries',str(job.get('max_retries',3))]
 if job['kind']=='e0':args+=['--expert-source',str(job['expert_panel']['root'])]
 if job.get('scene_panel'):args+=['--scene-panel',job['scene_panel']]
 sys.argv=[str(EVAL/'eae_launch.py'),*args]
 try:return eae_launch.main()
 finally:
  for f in locks:f.close()
if __name__=='__main__':main()
