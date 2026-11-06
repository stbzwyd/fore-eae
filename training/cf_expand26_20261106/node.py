"""Finite private CF pilot -> supported task collection -> new standalone pack.

Only spare A100-2 GPUs6/7 and optional night-time A100-1. Existing training,
evaluations and the frozen342866-frame pack are not modified.
"""
from pathlib import Path
import argparse,collections,concurrent.futures,datetime,fcntl,json,os,shlex,socket,subprocess,sys,time
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/cf_expand26_20261106'
sys.path.insert(0,str(E/'eval/gpu_pool_20261104'));import admission

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
 try:return json.loads(Path(p).read_text())
 except (OSError,ValueError):return {}
def put(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def status(manifest):
 m=read(manifest);rows=[];done=errors=skipped=0;bytask=collections.defaultdict(collections.Counter)
 for s in m.get('scene_attempts',[]):
  folder=Path(m['results_path'])/s['task']/f"episode{s['episode']:03d}";r=read(folder/'result.json')
  if r:
   done+=1;skipped+=bool(r.get('skipped'));bytask[s['task']]['scenes']+=1
   for row in r.get('rows',[]):
    # Match cf_expert_report.outcome, including its tightened hover judgment.
    o=row['label'] if row['label']!='execute' else row.get('result','error')
    if row.get('plan_success') and len(row.get('frames',[]))==1 and row['frames'][0]['verb']=='hover':
     import cf_expert_report;o=cf_expert_report.outcome(row)
    bytask[s['task']][row['kind']+':'+o]+=1
    if row['kind']!='true' and o=='followed':bytask[s['task']]['positive_cf']+=1
  elif (folder/'execution_error.json').exists():done+=1;errors+=1;bytask[s['task']]['technical_errors']+=1
  else:
   chunk=Path(m['results_path'])/'multihost/chunks'/f"{s['task']}__{s['episode']}"
   attempts=sorted(chunk.glob('attempt[0-9][0-9]'));last=read(attempts[-1]/'FINISHED.json') if attempts else {}
   if last and last.get('status')!='complete' and (len(attempts)>=4 or not last.get('environment_failure')):
    done+=1;errors+=1;bytask[s['task']]['technical_exhausted_before_scene']+=1
 return dict(expected=len(m.get('scene_attempts',[])),terminal=done,technical_errors=errors,expert_scene_failures=skipped,positive_cf=sum(c['positive_cf'] for c in bytask.values()),by_task=dict(bytask),utc=now())

def next_phase():
 probe=W/'PROBE_MANIFEST.json';s=status(probe);put(W/'PROBE_STATUS.json',s)
 if s['terminal']<s['expected']:return 'PROBE',probe
 bulk=W/'BULK_MANIFEST.json'
 if not bulk.exists():
  base=read(probe);tasks=[t for t in base['tasks'] if s['by_task'].get(t,{}).get('positive_cf',0)>0]
  oldscenes={t:[r for r in base['scene_attempts'] if r['task']==t][0] for t in tasks}
  scenes=[dict(task=t,episode=ep,seed=oldscenes[t]['seed']+ep) for t in tasks for ep in range(5,50)]
  full=dict(base,campaign='cf_expand26_20261106_bulk',tasks=tasks,scene_attempts=scenes,results_path=str(E/'eval/results/cf_expand26_20261106_bulk'),created_utc=now(),pilot_manifest=str(probe),tasks_without_positive_yet=[t for t in base['tasks'] if t not in tasks])
  put(bulk,full)
  with (E/'docs/G4_PROGRESS.md').open('a') as f:f.write('\n\n### '+now()+' CF26私有试采完成\n有已执行成功换命令示范的任务='+str(len(tasks))+'，接着采固定剩余45场/任务；未找到正例的任务不判成物理不可行。详情validation/cf_expand26_20261106/PROBE_STATUS.json。\n')
 s=status(bulk);put(W/'BULK_STATUS.json',s)
 if s['terminal']<s['expected']:return 'BULK',bulk
 return 'PACK',None

def priority_eval_wait():
 R=E/'validation/bn42_continue_20261106/eval_runtime';m=read(R/'MANIFEST.json')
 if not m:return False
 node=read(R/'nodes/a100-2/CURRENT.json').get('jobs',{})
 for j in m.get('jobs',[]):
  host=read(R/'groups'/j['task']/'HOST.json').get('host')
  if host=='a100-2' and node.get(j['name'],{}).get('status') not in ('COMPLETE','FAILED','CANCELLED'):return True
 return False

def idle(gpu):
 lines=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=20).strip();used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=20));return not lines and used<=256

def execute_one(manifest,gpu):
 inv=W/'runtime'/socket.gethostname()/'calls'/str(time.time_ns());inv.mkdir(exist_ok=False,parents=True)
 cmd=['/usr/bin/python3','-B','-u',str(H/'collector.py'),'--manifest',str(manifest),'--gpus',str(gpu),'--sims-per-gpu','1','--max-chunks','1','--receipt',str(inv/'RECEIPT.json'),'--execute']
 with (inv/'controller.log').open('ab') as log:
  p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  put(inv/'STARTED.json',dict(pid=p.pid,gpu=gpu,manifest=str(manifest),command=cmd,utc=now()));code=p.wait()
 put(inv/'EXIT.json',dict(returncode=code,utc=now()))
 receipt=read(inv/'RECEIPT.json')
 if code and receipt.get('run_directory'):
  result=read(Path(receipt['run_directory'])/'FINISHED.json')
  failed_env=any(r.get('attempts',[]) and r['attempts'][-1].get('environment_failure') for r in result.get('rows',[]))
  if not failed_env:return 0  # Item failure remains in receipts; continue other tasks.
 return code

def pack():
 with (W/'pack.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if (W/'PACK_READY.json').exists() or (W/'PACK_FAILURE.json').exists():return
  probe=read(W/'PROBE_MANIFEST.json');bulk=read(W/'BULK_MANIFEST.json');dest=E/'training/cf_demos/extra26_s4500000_20261106_v1'
  if not status(W/'PROBE_MANIFEST.json')['positive_cf']:
   put(W/'PACK_READY.json',dict(status='NO_POSITIVE_FOUND',utc=now()));return
  command=['/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python','-B',str(E/'training/build_cf_demos.py'),'--out',str(dest),probe['results_path']]
  if bulk.get('tasks'):command.append(bulk['results_path'])
  # Immutable failed partial output is never overwritten.
  if dest.exists() and not (dest/'summary.json').exists():put(W/'PACK_FAILURE.json',dict(error='Partial destination retained',path=str(dest)));return
  if not (dest/'summary.json').exists():
   with (W/'pack.log').open('ab') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
   if r.returncode:put(W/'PACK_FAILURE.json',dict(returncode=r.returncode,log=str(W/'pack.log'),utc=now()));return
  seg=json.loads((dest/'segments.json').read_text());positive=[r for r in seg if r['kind']!='true'];ready=dict(status='READY',cf_path=str(dest),frames=max((r['hi'] for r in seg),default=0),segments=len(seg),per_kind=dict(collections.Counter(r['kind'] for r in seg)),actual_cf_positive_tasks=sorted({r['task'] for r in positive}),actual_tasks=sorted({r['task'] for r in seg}),source_probe=str(W/'PROBE_MANIFEST.json'),source_bulk=str(W/'BULK_MANIFEST.json'),combined_with_old_pack=False,active_training_pack_unchanged=True,utc=now())
  put(dest/'DATA_READY.json',ready);put(W/'PACK_READY.json',ready)

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpus',default='6,7');a=p.parse_args();host=socket.gethostname();assert host in ('deepx-a100-40g-1','deepx-a100-40g-2')
 runtime=W/'runtime'/host;runtime.mkdir(exist_ok=True,parents=True)
 with (runtime/'owner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gpus=list(map(int,a.gpus.split(',')));active={};failures=collections.Counter()
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
   for _ in range(14*24*60*6):
    for gpu,future in list(active.items()):
     if future.done():
      try:code=future.result();failures[gpu]=failures[gpu]+1 if code else 0
      except Exception as ex:failures[gpu]+=1;put(runtime/f'GPU{gpu}_LAST_ERROR.json',dict(error=repr(ex),utc=now()))
      del active[gpu]
    with (W/'phase.lock').open('a') as phase_lock:
     fcntl.flock(phase_lock,fcntl.LOCK_EX);phase,manifest=next_phase()
    if phase=='PACK':
     if not active:pack();break
    elif admission.allow_new_work() and not (host.endswith('-2') and priority_eval_wait()):
     for gpu in gpus:
      if gpu not in active and failures[gpu]<3 and idle(gpu):active[gpu]=pool.submit(execute_one,manifest,gpu)
    reason='RUNNING_OR_WAIT_IDLE' if admission.allow_new_work() else 'WAIT_NIGHT_WINDOW'
    if host.endswith('-2') and priority_eval_wait():reason='WAIT_BN_CONTINUATION_EVAL_PRIORITY'
    put(runtime/'CURRENT.json',dict(host=host,phase=phase,status=reason,active_gpu_workers=sorted(active),controller_failures=dict(failures),utc=now()))
    if not active and all(failures[g]>=3 for g in gpus):
     put(runtime/'NEEDS_ATTENTION.json',dict(reason='Three consecutive infrastructure failures per GPU; individual failures retained',utc=now()))
     with (E/'docs/G4_PROGRESS.md').open('a') as f:f.write('\n\n### '+now()+' CF26队列停止\n'+host+' 连续环境失败达到三次，保留日志；其它训练和评测继续。详见validation/cf_expand26_20261106/runtime/。\n')
     break
    time.sleep(10)
if __name__=='__main__':
 sys.path.insert(0,str(E/'eval'));main()
