import datetime,hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];D=E/'validation/status_20261031/update_0917/runtime_audit';D.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('c',H/'controller_r3.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def identity(pid):
 p=Path('/proc')/str(pid)
 try:
  raw=(p/'stat').read_text().rsplit(')',1)[1].split();return dict(pid=pid,ppid=int(raw[1]),ticks=int(raw[19]),uid=p.stat().st_uid,argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v],state=raw[0])
 except OSError:return None
def exact(a):
 b=identity(a['pid']);return b and all(b[k]==a[k] for k in ['ticks','uid','argv']) and b['state']!='Z'
def write_once(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def stop(a,sig):
 if exact(a):os.kill(a['pid'],sig);return True
 return False
assert c.read(D/'CPU_ACCEPTANCE_R3.json')['status']=='PASS'
old=c.read(H/'runtime/keeper_r3.json');keeper=identity(old['pid']);controller=identity(old['processes']['controller']['pid'])
assert str(H/'keeper_r3.py') in keeper['argv'] and keeper['uid']==os.getuid()
assert all(controller[k]==old['processes']['controller'][k] for k in ['ticks','uid','argv'])
assert str(H/'controller_r2.py') in controller['argv']
roots=[]
for name,attempt in [('a100r2_20261030_e1_fm43_screen2',1),('a100r2_20261030_e1_fm43_screen2',2),('a100r2_20261030_e1_press43_screen2',1),('a100r2_20261030_e1_press43_screen2',2),('a100r2_20261030_e0_fm42_r0',1)]:
 folder=H/'runtime/attempts'/name/f'attempt{attempt}';job=c.read(folder/'job.json');started=c.read(folder/'STARTED.json');v=identity(started['pid'])
 assert v and v['uid']==os.getuid() and str(folder/'job.json') in v['argv'] and str(H/'runner_r2.py') in v['argv']
 assert v['ticks']==started['runner_identity']['ticks']
 roots.append(dict(folder=str(folder),job=job,identity=v))
processes={}
for p in Path('/proc').glob('[0-9]*'):
 v=identity(int(p.name))
 if v:processes[v['pid']]=v
for root in roots:
 wanted={root['identity']['pid']}
 while True:
  larger=wanted|{p for p,v in processes.items() if v['ppid'] in wanted}
  if larger==wanted:break
  wanted=larger
 root['tree']=[processes[p] for p in sorted(wanted)]
 assert all(v['uid']==os.getuid() for v in root['tree'])
 out=Path(root['job']['out']);root['snapshot']={n:c.read(out/n) for n in ['summary.json','status.json','spec.json','BATCH_LAUNCH.json']}
for name in ['a100r2_20261030_e1_press43_screen2','a100r2_20261030_e0_fm42_r0']:
 folder=H/'runtime/attempts'/name/'attempt0';r=c.read(folder/'STARTED.json');assert r['pid'] not in {v['pid'] for root in roots for v in root['tree']}
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
record=dict(utc=c.now(),old_keeper=keeper,old_controller=controller,duplicate_roots=roots,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'controller_r3.py',H/'keeper_r4.py',H/'TECHNICAL_HOLD_E0_20261031.json']})
write_once(D/f'PRE_TAKEOVER_{stamp}.json',record)
write_once(D/f'PRE_STATE_{stamp}.json',c.read(H/'runtime/state.json'))
write_once(H/f'CURRENT.before_controller_r3.{stamp}.json',c.read(H/'CURRENT.json'))
# First disable the old CPU guardian, then its controller, without a group kill.
assert stop(keeper,signal.SIGTERM)
time.sleep(.5);assert stop(controller,signal.SIGTERM)
time.sleep(.5)
assert not exact(keeper) and not exact(controller)
# All five exact process trees have been proven our accidental duplicate attempts.
termination=[]
for root in roots:
 for v in root['tree']:
  if stop(v,signal.SIGTERM):termination.append(dict(pid=v['pid'],signal='SIGTERM',ticks=v['ticks']))
time.sleep(3)
for root in roots:
 for v in root['tree']:
  if stop(v,signal.SIGKILL):termination.append(dict(pid=v['pid'],signal='SIGKILL',ticks=v['ticks']))
 folder=Path(root['folder']);receipt=dict(status='INTERRUPTED_DUPLICATE_SCHEDULER',utc=c.now(),reason='Accidental retry from old controller exec-argv race; earliest attempt0 preserved; no score selection',process_tree=root['tree'],summary_before=root['snapshot']['summary.json'],source_takeover=str(D/f'PRE_TAKEOVER_{stamp}.json'))
 write_once(folder/f'INTERRUPTED_DUPLICATE_SCHEDULER_{stamp}.json',receipt)
 c.collect(folder/'registry.json',root['job'],'INTERRUPTED_DUPLICATE_SCHEDULER',folder)
write_once(D/f'DUPLICATE_STOPPED_{stamp}.json',dict(utc=c.now(),signals=termination,remaining_exact=[v for root in roots for v in root['tree'] if exact(v)]))
with (H/'runtime'/f'keeper_r4_{stamp}.log').open('x') as log:
 p=subprocess.Popen(['setsid','nohup','/usr/bin/python3','-B','-u',str(H/'keeper_r4.py')],cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8'))
current=c.read(H/'CURRENT.json');current.update(active_keeper=str(H/'runtime/keeper_r4.json'),cpu_guardian_revision='keeper_r4_controller_r3',technical_e0_hold=str(H/'TECHNICAL_HOLD_E0_20261031.json'),takeover_receipt=str(D/f'PRE_TAKEOVER_{stamp}.json'),updated_utc=c.now())
c.atomic(H/'CURRENT.json',current)
write_once(D/f'TAKEOVER_STARTED_{stamp}.json',dict(utc=c.now(),keeper_pid=p.pid,current=current))
print(json.dumps(dict(status='STARTED',keeper_pid=p.pid,stopped_duplicate_trees=len(roots),receipt=str(D/f'PRE_TAKEOVER_{stamp}.json'))))
