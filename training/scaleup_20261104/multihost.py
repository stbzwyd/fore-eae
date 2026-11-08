"""Assign each approved scale-up arm once to a data-ready, idle eight-GPU host."""
from pathlib import Path
import concurrent.futures,datetime,fcntl,json,os,shlex,socket,subprocess,time
H=Path(__file__).resolve().parent;E=H.parents[1];W=H/'multihost_runtime';REMOTE='/home/yandong.wang/.local/bin/fore-remote'
HOSTS=['a100-1','a100-2','a100-3','h20-3','h20-4','h20-1','h20-2']
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def capture(host,code,timeout=35):
 if host=='a100-3':r=subprocess.run(['python3','-c',code],capture_output=True,text=True,timeout=timeout)
 else:r=subprocess.run([REMOTE,host,'--purpose','status','--command',shlex.join(['python3','-c',code])],capture_output=True,text=True,timeout=timeout)
 if r.returncode:raise RuntimeError(r.stderr[-1200:])
 return json.loads(r.stdout)
def snapshot(host):
 code="""import json,socket,sys
from pathlib import Path
E=Path("""+repr(str(E))+""")
sys.path.insert(0,str(E/'eval/gpu_pool_20261104'))
import common as c
r=c.gpu_snapshot()
p=E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1/DATA_READY.json'
r['data_ready']=p.exists() and json.loads(p.read_text()).get('status')=='READY'
r['arms']={}
for arm in ['fm','bottleneck']:
 q=E/'training/scaleup_20261104/runtime/arms'/arm/'CURRENT.json'
 d=json.loads(q.read_text()) if q.exists() else {}
 phase=d.get('phase','')
 label=phase.removeprefix('RUNNING_').removeprefix('ADOPTING_')
 receipt=E/'training/scaleup_20261104/runtime/arms'/arm/'jobs'/label/'STARTED.json'
 if receipt.is_file():d['stage_started_utc']=json.loads(receipt.read_text()).get('started_utc')
 if label==arm+'_smoke50':label=arm+'_s1_smoke50'
 metric=E/'training/scaleup_20261104/runtime/metrics'/label/'STEP.json'
 if metric.is_file():d['training_metrics']=json.loads(metric.read_text())
 r['arms'][arm]=d
print(json.dumps(r))"""
 try:return dict(status='OK',**capture(host,code))
 except Exception as ex:return dict(status='UNREACHABLE',error=repr(ex),utc=now())
def run():
 W.mkdir(exist_ok=True)
 with (W/'dispatcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*120):
   if read(H/'MULTIHOST_RELEASE.json').get('status')!='RELEASED':return
   with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:state=dict(zip(HOSTS,pool.map(snapshot,HOSTS)))
   assignments={a:read(W/(a+'_HOST.json')) for a in ['bottleneck','fm']};claimed={v.get('host') for v in assignments.values() if v}
   for arm in ['bottleneck','fm']:
    if assignments[arm]:continue
    for host,v in state.items():
     if host in claimed or not v.get('data_ready') or v.get('idle_gpu_indices')!=list(range(8)):continue
     cmd=['/usr/bin/python3','-B','-u',str(H/'finite_queue.py'),'--arm',arm,'--supervise'];log=H/'runtime/arms'/arm/'supervisor_launch.log';shell='mkdir -p '+shlex.quote(str(log.parent))+'; nohup '+shlex.join(cmd)+' > '+shlex.quote(str(log))+' 2>&1 < /dev/null &'
     if host=='a100-3':
      log.parent.mkdir(exist_ok=True,parents=True)
      with log.open('ab') as f:p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
      result=dict(returncode=0,pid=p.pid)
     else:
      r=subprocess.run([REMOTE,host,'--purpose','deploy','--command',shell],capture_output=True,text=True,timeout=40);result=dict(returncode=r.returncode,stderr=r.stderr[-1000:])
     if result['returncode']!=0:put(W/f'{arm}_{host}_LAUNCH_ERROR.json',dict(utc=now(),**result));continue
     receipt=dict(host=host,arm=arm,utc=now(),command=cmd,launch=result,recipe='Frozen342866 pack, S1 1000 + main9000, seed42 batch64 FSDP8');put(W/(arm+'_HOST.json'),receipt);assignments[arm]=receipt;claimed.add(host);break
   phases={a:(state.get(v.get('host'),{}).get('arms',{}).get(a,{}) if v else {}) for a,v in assignments.items()}
   put(W/'CURRENT.json',dict(utc=now(),status='RUNNING_OR_WAIT_DATA_READY_EIGHT_GPUS',assignments=assignments,arms=phases,hosts=state))
   for arm,phase in phases.items():
    if phase.get('phase') not in ['FAILED','NEEDS_ATTENTION']:continue
    alert=W/(arm+'_NEEDS_ATTENTION.json')
    if read(alert).get('failed_utc')!=phase.get('utc'):
     put(alert,dict(utc=now(),failed_utc=phase.get('utc'),host=assignments[arm].get('host'),state=phase,
         reason='Trainer stopped; retain failure, do not silently treat supervisor presence as training'))
     guard=W/'progress_append.lock'
     with guard.open('a') as lock:
      fcntl.flock(lock,fcntl.LOCK_EX)
      with (E/'docs/G4_PROGRESS.md').open('a') as out:
       out.write('\n扩大训练停止告警 '+now()+'：'+arm+' @ '+str(assignments[arm].get('host'))+' '+str(phase.get('error',phase.get('phase')))+'；失败原件保留，等待具体故障修复。\n')
   if all(v.get('phase')=='ARM_COMPLETE' for v in phases.values()):return
   time.sleep(30)
if __name__=='__main__':run()
