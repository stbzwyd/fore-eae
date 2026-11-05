"""Finite C/D subprocess and VRAM receipt. Resource/I1 gates are upstream.
No retry, no scheduling loop, no implicit selection between D interpretations.
"""
import argparse,datetime as dt,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
NAMES={'C':'explore_e4_w01_keepfm_s42','D':'motiona100_20261031_v2_push_presshalf_s43'}
def main():
 if (HERE/'CANCEL_NEW_JOBS.json').exists():
  print(json.dumps({'status':'CANCELLED_BY_DECISION_20261105','gpu_started':False}));return
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['C','D'],required=True);p.add_argument('--phase',choices=['smoke','train'],required=True);p.add_argument('--allocation',choices=['standard_fixed','return_standard']);a=p.parse_args()
 if a.arm=='D' and a.allocation is None:p.error('D requires explicit confirmed allocation')
 if a.arm=='C' and a.allocation:p.error('No allocation for C')
 if os.environ.get('JAX_PLATFORMS')=='cpu':raise ValueError('GPU training cannot inherit CPU diagnostic JAX_PLATFORMS')
 visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
 if len(visible)!=8 or len(set(visible))!=8:raise ValueError('Explicit eight distinct CUDA_VISIBLE_DEVICES required; upstream must first drain evaluations')
 stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 out=ROOT/'validation/four_tweaks_20261031/executions'/f'{a.arm}_{a.phase}_{stamp}'
 out.mkdir(parents=True,exist_ok=False)
 command=[sys.executable,str(HERE/('launch_keep.py' if a.arm=='C' else 'launch_presshalf.py')),'--mode','train']
 if a.phase=='smoke':command+=['--smoke-steps','50']
 if a.allocation:command+=['--allocation',a.allocation]
 receipt=dict(arm=a.arm,phase=a.phase,allocation=a.allocation,command=command,visible_devices=visible,start_utc=stamp,resource_gate='External finite queue; I1 first-stage complete before C; no GPU overlap')
 (out/'START.json').write_text(json.dumps(receipt,indent=2)+'\n')
 # Only the child process launched here is observed. No pkill or other jobs touched.
 with (out/'process.log').open('x') as log,(out/'gpu_memory.jsonl').open('x',buffering=1) as mem:
  child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  receipt['pid']=child.pid;peak={}
  def birth(pid):
   try:return Path('/proc') .joinpath(str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
   except (FileNotFoundError,IndexError):return None
  child_birth=birth(child.pid);receipt['process_start_ticks']=child_birth
  def stop(sig,frame):
   # User rule: precise PID with birth verification; never signal a process group.
   if child_birth is not None and birth(child.pid)==child_birth:
    os.kill(child.pid,sig)
  signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
  while child.poll() is None:
   try:
    q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
    rows=[]
    for line in q.stdout.splitlines():
     idx,used,total=[x.strip() for x in line.split(',')]
     if idx in visible:rows.append(dict(gpu=idx,used_MiB=float(used),total_MiB=float(total)));peak[idx]=max(peak.get(idx,0),float(used))
    mem.write(json.dumps(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),gpus=rows))+'\n')
   except Exception as e:mem.write(json.dumps(dict(error=type(e).__name__+': '+str(e)))+'\n')
   time.sleep(5)
  receipt.update(exit_code=child.returncode,peak_device_memory_MiB=peak,end_utc=dt.datetime.now(dt.timezone.utc).isoformat())
  if a.arm=='C':
   traces=ROOT/'validation/loss_common_input_20261026/runs'
   matches=[d for d in traces.glob('*'+NAMES['C']+'*') if (d/'keep_steps.jsonl').is_file() and (d/'keep_steps.jsonl').stat().st_mtime>=dt.datetime.strptime(stamp,'%Y%m%dT%H%M%SZ').replace(tzinfo=dt.timezone.utc).timestamp()]
   if len(matches)==1:
    metrics=[json.loads(x) for x in (matches[0]/'keep_steps.jsonl').read_text().splitlines()]
    receipt['keep_trace']=str(matches[0]/'keep_steps.jsonl');receipt['step0']=[r for r in metrics if r['update_start']==0];receipt['step50']=[r for r in metrics if r['update_start']==50]
    receipt['scale_pass']=bool(metrics) and all(r['keep_to_fm']<=100 for r in metrics)
   else:receipt['metric_lookup_error']=[str(d) for d in matches]
  receipt['status']='COMPLETE' if child.returncode==0 else 'FAILED'
  (out/'RESULT.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt,indent=2));return child.returncode
if __name__=='__main__':raise SystemExit(main())
