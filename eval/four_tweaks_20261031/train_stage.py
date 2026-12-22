"""One authorized C/D stage, no retries; inherited GPU locks survive parent death."""
import argparse,datetime,json,math,os,re,subprocess,sys,time,traceback
from pathlib import Path
from followup_core import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['C','D'],required=True);p.add_argument('--phase',choices=['smoke','train'],required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--lock-fds',required=True);a=p.parse_args()
 folder=a.folder;folder.mkdir(parents=True,exist_ok=True);fds=tuple(map(int,a.lock_fds.split(',')))
 # Descriptor ownership is inherited from the coordinator; don't reopen locks.
 if len(fds)!=9 or any(not os.path.exists('/proc/self/fd/'+str(x)) for x in fds):raise ValueError('Need a100-train plus eight GPU lock descriptors')
 ready=read(E/'validation/four_tweaks_20261031/READY.json');release=read(ready['release_path'])
 if sha(ready['release_path'])!=ready['release_sha256']:raise ValueError('Training release changed')
 for group in ['new_source_sha256','unchanged_dependency_sha256']:
  for path,value in release[group].items():
   if sha(path)!=value:raise ValueError('Training source changed '+path)
 command=ready['commands'][a.arm][a.phase];before=set((E/'validation/four_tweaks_20261031/executions').glob('*'))
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',OMP_NUM_THREADS='8')
 start=now();once(folder/'STAGE_START.json',dict(utc=start,command=command,arm=a.arm,phase=a.phase,release=ready['release_path'],release_sha256=ready['release_sha256']))
 with (folder/'wrapper.log').open('x') as log:
  child=subprocess.Popen(command,cwd=E,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds)
  sys.path.insert(0,str(E/'eval'));from g4_keeper import identity
  atomic(folder/'CHILD.json',identity(child.pid));rc=child.wait()
 found=[x for x in (E/'validation/four_tweaks_20261031/executions').glob(a.arm+'_'+a.phase+'_*') if x not in before and (x/'RESULT.json').is_file()]
 if len(found)!=1:raise RuntimeError('Expected one durable wrapper result; no automatic relaunch')
 result_path=found[0]/'RESULT.json';v=read(result_path)
 if rc or v.get('exit_code')!=0:raise RuntimeError('Training stage exit nonzero '+str(rc)+'; '+str(result_path))
 # Adapt durable native command/exit into the existing scalar50 checker format.
 command_record=dict(argv=v['command'],log=str(found[0]/'process.log'),wrapper_result=str(result_path),wrapper_result_sha256=sha(result_path))
 once(folder/'command.json',command_record);once(folder/'STARTED.json',dict(argv=v['command'],utc=datetime.datetime.strptime(v['start_utc'],'%Y%m%dT%H%M%SZ').replace(tzinfo=datetime.timezone.utc).isoformat()))
 once(folder/'EXIT.json',dict(returncode=0,utc=v['end_utc'],command_sha256=sha(folder/'command.json'),wrapper_result_sha256=sha(result_path)))
 cpu=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
 if a.phase=='smoke':
  completed=subprocess.run([PY,str(E/'training/exploration_20261027/verify_smoke_50.py'),'--job-dir',str(folder),'--exp-base',NAMES[a.arm]],capture_output=True,text=True,env=cpu,timeout=600)
  once(folder/'SCALAR_CHECK_PROCESS.json',dict(exit=completed.returncode,stdout=completed.stdout,stderr=completed.stderr))
  if completed.returncode:raise RuntimeError('Saved scalar50 acceptance failed')
  proof=json.loads(completed.stdout)
  if a.arm=='C':
   if not v.get('scale_pass') or len(v.get('step0',[]))!=1 or len(v.get('step50',[]))!=1 or len(v.get('peak_device_memory_MiB',{}))!=8:raise RuntimeError('C keep/50/VRAM acceptance incomplete')
   proof.update(keep_step0=v['step0'],keep_step50=v['step50'],peak_device_memory_MiB=v['peak_device_memory_MiB'],keep_scale_pass=True)
 else:
  cp=E/'checkpoints/pi05_aloha_full_base'/NAMES[a.arm]/'5000'
  for x in ['_CHECKPOINT_METADATA','params/_METADATA','train_state/_METADATA']:
   if not (cp/x).is_file():raise ValueError('Incomplete checkpoint '+str(cp/x))
  text=(found[0]/'process.log').read_text(errors='replace');rows=[]
  for match in re.finditer(r'Step (\d+): ([^\r\n]+)',text):
   row={k:float(value) for k,value in re.findall(r'(\w+)=([+\-\w.eE]+)',match[2])}
   if row and not all(math.isfinite(value) for value in row.values()):raise ValueError('Nonfinite training log')
   if 'loss' in row:rows.append(row)
  if not rows:raise ValueError('No normal finite training metric')
  code="import json,sys,tensorstore as t;p=sys.argv[1];d='zarr3' if json.load(open(p+'/train_state/_METADATA')).get('use_zarr3') is True else 'zarr';a=t.open({'driver':d,'kvstore':{'driver':'ocdbt','base':'file://'+p+'/train_state/'},'path':'step'},open=True,read=True,write=False).result();print(json.dumps({'saved_step':int(a.read().result())}))"
  completed=subprocess.run([PY,'-c',code,str(cp)],capture_output=True,text=True,env=cpu,timeout=600,check=True);proof=json.loads(completed.stdout)
  if proof['saved_step']!=5000:raise ValueError('Saved state not5000')
  proof.update(checkpoint=str(cp),status='PASS',visible_loss_rows=len(rows),last_metrics=rows[-1],peak_device_memory_MiB=v['peak_device_memory_MiB'])
 proof.update(arm=a.arm,phase=a.phase,seed=42 if a.arm=='C' else 43,exit_code=0,wrapper_result=str(result_path),wrapper_result_sha256=sha(result_path),finished_utc=now())
 once(folder/'COMPLETION.json',proof);once(folder/'TERMINAL.json',dict(status='COMPLETE',utc=now(),completion=str(folder/'COMPLETION.json'),completion_sha256=sha(folder/'COMPLETION.json')))
if __name__=='__main__':
 try:main()
 except Exception:
  args=sys.argv;folder=Path(args[args.index('--folder')+1]);once(folder/'TERMINAL.json',dict(status='FAILED',utc=now(),error=traceback.format_exc(),automatic_training_retry=False));raise
