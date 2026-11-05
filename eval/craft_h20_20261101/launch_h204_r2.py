"""NEW formal A100 batch adapter over the unchanged mature EAE launcher."""
import argparse,fcntl,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EVAL=ROOT/'eval';sys.path.insert(0,str(EVAL))
sys.path.insert(0,str(EVAL/'gpu_pool_20261104'))
import admission as gpu_admission
SERVERS={'craft':HERE/'serve_craft_isolated.py','plain':HERE/'serve_fm_isolated.py','cfg':EVAL/'explore_cfg_metadata_serve_20261027.py','bridgepos':ROOT/'training/exploration_round2_20261029/bridge_position_serve.py'}
SERVERS.update({key:ROOT/'training/small_pilots_20261105/serve.py' for key in ('smallpilot_m2','smallpilot_weighted')})
SERVICE_ARGS={'smallpilot_m2':['--arm','m2'],'smallpilot_weighted':['--arm','weighted']}

def route_small_pilot_outputs(job, launcher):
 if not job.get('small_pilot'):return
 physical=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results')
 if Path(job['out'])!=physical/job['name']:raise ValueError('Pilot output must be the canonical physical shared directory')
 source=launcher.HERE
 class LaunchRoot(os.PathLike):
  def __fspath__(self):return os.fspath(source)
  def __truediv__(self,name):return physical if name=='results' else source/name
 launcher.HERE=LaunchRoot()

def acquire_in_window(gpus, wait_path):
 """Wait without GPU locks; once admitted, this whole evaluation may finish."""
 while True:
  window=gpu_admission.decision()
  if window['allowed']:
   locks=[]
   try:
    for gpu in gpus:
     for directory in [ROOT/'validation',ROOT/'validation/recovery_20261026']:
      lock=directory/('gpu'+str(gpu)+'.lock');lock.parent.mkdir(exist_ok=True,parents=True)
      f=lock.open('a');locks.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if gpu_admission.allow_new_work():return locks
   except BaseException:
    for f in locks:f.close()
    raise
   # A boundary crossed while acquiring the locks. Release them before the
   # wait, so a waiting CPU launcher never reserves a daytime GPU.
   for f in locks:f.close()
   window=gpu_admission.decision()
  wait_path.parent.mkdir(parents=True,exist_ok=True)
  temp=wait_path.with_name(wait_path.name+'.'+str(os.getpid())+'.tmp')
  temp.write_text(json.dumps(dict(phase='WAIT_NIGHT_WINDOW',time=time.time(),gpu_locks_held=False,**window),indent=2)+'\n');os.replace(temp,wait_path)
  time.sleep(20)

def ticks(pid):
 try:return int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19])
 except OSError:return None
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',type=int,default=1);a=p.parse_args();job=json.loads(a.job.read_text());gpus=[int(x) for x in a.gpus.split(',')];locks=[];owned={}
 if socket.gethostname()!='dsw-256313-7c5577578f-l44qk' or not set(gpus)<=set(range(8)):raise ValueError('H20-4 only, allocated idle GPUs0–7')
 locks=acquire_in_window(gpus,a.job.parent/'WAIT_NIGHT_WINDOW.json')
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20);rows={int(x.split(',')[0]):[v.strip() for v in x.split(',')] for x in raw.splitlines()};selected={rows[i][1] for i in gpus};apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
 if any(x.split(',')[-1].strip() in selected for x in apps.splitlines() if x.strip()):raise ValueError('Selected GPU already has compute process; no signal')
 if any(int(rows[i][2])<70000 or int(rows[i][3])>256 for i in gpus):raise ValueError('Expected >=70GB idle cards; no oversubscription')
 required=['params/_METADATA'] if job.get('checkpoint_layout')=='params_assets_verified' else ['_CHECKPOINT_METADATA','params/_METADATA']
 for path in required:
  if not (Path(job['checkpoint'])/path).is_file():raise ValueError('Missing completed source checkpoint metadata')
 if job.get('checkpoint_layout')=='params_assets_verified':
  if not (Path(job['checkpoint'])/'assets').is_dir() or len(job.get('checkpoint_evidence',[]))<2:raise ValueError('Interpolated checkpoint needs assets, manifest SHA and service acceptance SHA')
 if job['kind']=='e0':
  from e0_fixed_panel_contract_20261031 import load_panel
  load_panel(job['expert_panel'],job['tasks'],job['episodes'])
 receipt=json.loads(Path(job['checkpoint_receipt']).read_text())
 if receipt.get('status')!='PASS' or receipt.get('verified') is not True or receipt['checkpoint_dir']!=job['checkpoint']:raise ValueError('Checkpoint verification receipt invalid')
 for row in receipt['files']:
  st=(Path(job['checkpoint'])/row['path']).stat()
  if st.st_size!=row['size'] or st.st_mtime_ns!=row['mtime_ns']:raise ValueError('Verified checkpoint file stat changed: '+row['path'])
 for proof in job.get('checkpoint_evidence',[]):
  if hashlib.sha256(Path(proof['path']).read_bytes()).hexdigest()!=proof['sha256']:raise ValueError('Completed checkpoint evidence changed')
 if job['service']=='bridgepos':
  from round2_eval_launch_20261029 import server_ready
  if not server_ready('bridgepos'):raise ValueError('Frozen bridge position server not READY')
 out=Path(job['out']);out.mkdir(exist_ok=True,parents=True);receipt=out/'BATCH_LAUNCH.json';meta=dict(batch_id=job['batch_id'],machine='h20-4',hostname=socket.gethostname(),job=job,gpus=gpus,sims_per_gpu=a.sims_per_gpu,selected_gpu_rows={i:rows[i] for i in gpus},compute_apps_before=apps,OMP_NUM_THREADS='8',job_sha256=hashlib.sha256(a.job.read_bytes()).hexdigest(),worker_unchanged=True,noise_replicate=job['replicate'],started_epoch=time.time(),pid=os.getpid(),start_ticks=ticks(os.getpid()))
 with receipt.open('x') as f:json.dump(meta,f,indent=2)
 import eae_launch
 route_small_pilot_outputs(job,eae_launch)
 if job['kind']=='e0':
  import step_artifacts
  from e0_fixed_panel_contract_20261031 import copy_strict
  binding=job['expert_panel']
  with (out/'EXPERT_PANEL_BINDING.json').open('x') as f:json.dump(binding,f,indent=2)
  def strict_copy(source,destination,tasks,episodes):
   if Path(source).resolve()!=Path(binding['root']).resolve():raise ValueError('Unexpected expert source')
   return copy_strict(binding,destination,tasks,episodes)
  step_artifacts.copy_experts=strict_copy
 simenv=eae_launch.sim_environment
 eae_launch.sim_environment=lambda env,gpu:dict(simenv(env,gpu),VK_ICD_FILENAMES='/etc/vulkan/icd.d/nvidia_icd.json')
 clean=eae_launch.clean_environment
 eae_launch.clean_environment=lambda:dict(clean(),OMP_NUM_THREADS='8')
 class Proxy:
  def __getattr__(self,name):return getattr(subprocess,name)
  def Popen(self,argv,*args,**kw):
   argv=list(argv)
   if str(EVAL/'eae_serve.py') in argv:
    argv[argv.index(str(EVAL/'eae_serve.py'))]=str(SERVERS[job['service']])
    argv+=SERVICE_ARGS.get(job['service'],[])
    if job['service']=='cfg':argv+=['--guidance-scale',str(job['guidance_scale'])]
   if job['kind']=='e0':argv=[str(HERE/'step_eval_fixed_panel_20261031.py') if str(x)==str(EVAL/'step_eval.py') else x for x in argv]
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
