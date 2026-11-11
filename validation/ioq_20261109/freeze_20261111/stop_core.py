import datetime, importlib.util, json, os, signal, subprocess, time
from pathlib import Path
E=Path(__file__).resolve().parents[3]
O=Path(__file__).resolve().parent
W=O.parent
name='ioq1109_ioq_20261109_bn32_s42__core160_r0'
s=importlib.util.spec_from_file_location('ids',E/'validation/coverage_drain_20261109/reload_cpu_controllers.py'); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def atom(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def read(p):
 return json.loads(p.read_text()) if p.exists() else {}
start=read(W/'jobs'/name/'attempt0/STARTED.json')
root=m.identity(1471844)
assert root['uid']==os.getuid() and root['start_ticks']==501002675,root
assert any(name in a for a in root['argv']),root
rows={}
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try: rows[int(p.name)]=m.identity(int(p.name))
  except (OSError,ValueError,IndexError): pass
selected={root['pid']};depth={root['pid']:0}
while True:
 new={p for p,r in rows.items() if r['ppid'] in selected and p not in selected}
 if not new:break
 for p in new:depth[p]=depth[rows[p]['ppid']]+1
 selected|=new
identities=[rows[p] for p in selected]
assert all(r['uid']==os.getuid() for r in identities)
summary_path=W/'results/ioq_20261109_bn32_s42'/name/'summary.json'
summary=read(summary_path);before=m.gpu_pids();utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
receipt=dict(status='STOP_REQUESTED_BY_USER',utc=utc,job=name,host='a100-1',gpu=4,owner=root,tree=identities,started=start,summary_before=summary,summary_path=str(summary_path),gpu_pids_before=before)
atom(O/'CORE_STOP_BEFORE.json',receipt)
terminal=dict(status='STOPPED_BY_USER',utc=utc,job=name,reason='claude-experiment-freeze-20261111',scientific_failure=False,partial_results_preserved=True,stop_receipt=str(O/'CORE_STOPPED.json'))
atom(W/'jobs'/name/'TERMINAL.json',terminal)
sent=[]
for p in sorted(selected,key=lambda p:depth[p],reverse=True):
 old=rows[p]
 try:cur=m.identity(p)
 except OSError:continue
 if cur['uid']!=old['uid'] or cur['start_ticks']!=old['start_ticks'] or cur['argv']!=old['argv']:raise RuntimeError('PID identity changed')
 os.kill(p,signal.SIGTERM);sent.append(p)
for _ in range(15):
 alive=[]
 for p in selected:
  try:
   cur=m.identity(p)
   stat=Path('/proc',str(p),'stat').read_text().split(') ',1)[1].split()[0]
   if cur['start_ticks']==rows[p]['start_ticks'] and stat!='Z':alive.append(p)
  except OSError:pass
 if not alive:break
 time.sleep(1)
after=m.gpu_pids()
receipt.update(status='STOPPED_BY_USER' if not alive else 'STOP_SENT_SOME_EXITING',utc_completed=datetime.datetime.now(datetime.timezone.utc).isoformat(),signals_sent=sent,alive_remaining=alive,gpu_pids_after=after,summary_after=read(summary_path),gpu_snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
atom(O/'CORE_STOPPED.json',receipt)
print(json.dumps({k:receipt[k] for k in ['status','signals_sent','alive_remaining','summary_after','gpu_snapshot']}))
