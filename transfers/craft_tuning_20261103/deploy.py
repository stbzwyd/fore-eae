"""Retire only the idle old transfer controller; reuse existing authenticated SSH."""
import importlib.util,json,os,signal,subprocess,time,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'transfers/craft_objective_20261101'
spec=importlib.util.spec_from_file_location('aux03_new_handoff',HERE/'handoff.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
h.verify_package()
def identity(pid):
 p=Path('/proc',str(pid));v=h.identity(pid);v['uid']=p.stat().st_uid;v['state']=p.joinpath('stat').read_text().rsplit(')',1)[1].split()[0];return v
def alive(record):
 try:r=identity(record['pid']);return all(r[k]==record[k] for k in ('start_ticks','argv','uid')) and r['state']!='Z'
 except OSError:return False
state=json.loads((OLD/'STATE.json').read_text());supervisor=json.loads((OLD/'SUPERVISOR.json').read_text())
if state['status'] not in ['WAIT_CHECKPOINT','COMPLETE','COMPLETE_WITH_FAILURES']:raise RuntimeError('Old transfer is active; no retirement')
who=[identity(supervisor['owner']['pid']),identity(supervisor['child']['pid'])]
for r,mode in zip(who,['supervise','watch']):
 assert r['uid']==os.getuid() and r['argv'][-2:]==[str(OLD/'handoff.py'),mode]
 assert r['start_ticks']==supervisor['owner' if mode=='supervise' else 'child']['start_ticks']
h.atomic(HERE/'BEFORE_DEPLOY.json',dict(old_state=state,old_supervisor=supervisor,identities=who))
ping=h.transport.remote(dict(action='ping'));assert ping['ok']
for r in who:
 if alive(r):os.kill(r['pid'],signal.SIGTERM)
 deadline=time.monotonic()+15
 while alive(r) and time.monotonic()<deadline:time.sleep(.1)
 if alive(r):raise RuntimeError('Old transfer controller did not exit')
(HERE/'completed').mkdir(exist_ok=True)
for p in (OLD/'completed').glob('*.json'):
 if p.stem in h.EXPECTED:shutil.copy2(p,HERE/'completed'/p.name)
with (HERE/'supervisor_boot.log').open('x') as out:
 child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'handoff.py'),'supervise'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
new=identity(child.pid)
receipt=dict(status='NEW_TRANSFER_STARTED',utc=h.utc(),old_retired=who,new_supervisor=new,existing_channel_ping=ping,expected=sorted(h.EXPECTED),completed_copied=[p.stem for p in (HERE/'completed').glob('*.json')])
h.atomic(HERE/'DEPLOYMENT.json',receipt)
h.atomic(OLD/'STATE.json',dict(status='DELEGATED_TO_TUNING',utc=h.utc(),completed=state.get('completed',[]),failed=state.get('failed',[]),new_state=str(HERE/'STATE.json'),new_supervisor=new))
h.atomic(OLD/'SUPERVISOR.json',dict(status='DELEGATED_TO_TUNING',utc=h.utc(),new_supervisor=new,new_state=str(HERE/'STATE.json')))
print(json.dumps(receipt))
