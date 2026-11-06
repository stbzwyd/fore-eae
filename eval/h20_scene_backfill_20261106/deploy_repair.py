from pathlib import Path
import json,subprocess,shlex
E=Path(__file__).resolve().parents[2];W=E/'validation/h20_scene_backfill_20261106';S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/h20_scene_backfill_20261106');REMOTE='/home/yandong.wang/.local/bin/fore-remote'
def remote(host,code,payload=None):
 r=subprocess.run([REMOTE,host,'--purpose','deploy','--command',shlex.join(['python3','-c',code])],input=json.dumps(payload) if payload is not None else None,capture_output=True,text=True,timeout=60)
 if r.returncode:raise RuntimeError(r.stderr+r.stdout)
 print(host,r.stdout[-4000:])
 return r.stdout
files={str(E/'eval/h20_scene_backfill_20261106/node.py'):(E/'eval/h20_scene_backfill_20261106/node.py').read_text(),str(S/'MANIFEST.json'):(W/'MANIFEST.json').read_text()}
remote('h20-3',"import sys,json;from pathlib import Path\nfor n,s in json.load(sys.stdin).items():\n p=Path(n);p.write_text(s);p.chmod(0o666)\nprint('Shared node source and manifest deployed')",files)
remote('h20-3',"import sys;from pathlib import Path;p=Path('/home/yandong.wang/a100root'+"+repr(str(E/'eval/h20_scene_backfill_20261106/node.py'))+");p.parent.mkdir(parents=True,exist_ok=True);p.write_text(sys.stdin.read());print('Legacy namespace source updated')",None) if False else None
remote('h20-3',"import json,sys;from pathlib import Path;p=Path('/home/yandong.wang/a100root'+"+repr(str(E/'eval/h20_scene_backfill_20261106/node.py'))+");p.write_text(json.load(sys.stdin));print('Namespace node deployed')",(E/'eval/h20_scene_backfill_20261106/node.py').read_text())
a=json.loads((W/'LIVE_WORKER_ADOPTION.json').read_text())
for host,z in a.items():
 code="""import sys,json,time,os;from pathlib import Path
w=Path(%r);items=json.load(sys.stdin);result=[]
for x in items:
 d=w/'jobs'/x['job']/x['attempt'];p=Path('/proc')/str(x['pid'])/'cmdline'
 try:running='unseen_e0_20261106/worker.py' in p.read_bytes().decode()
 except OSError:running=False
 if not running:continue
 for f in ['STARTED.json','EXIT.json']:
  q=d/f
  if q.exists():q.rename(d/(f+'.before_adoption_'+str(time.time_ns())))
 (d/'STARTED.json').write_text(json.dumps(dict(owner=dict(pid=x['runner_pid'],start_ticks=x['runner_start_ticks']),host=%r,gpu=int(x['gpu']),utc='2026-11-06 ownership repair',adopted_original_trainer=x['pid'])))
 (d/'LAUNCH_LEASE.json').write_text(json.dumps(dict(host=%r,adopted=True,pid=x['pid'])))
 result.append(x['job'])
print(json.dumps(dict(adopted=result)))
"""%(str(S),host,host)
 remote(host,code,z['live_original_workers'])
# All controllers are paused; mark validated completed roots and protect all prior launches.
remote('h20-3',"""import json,time;from pathlib import Path
w=Path(%r);m=json.loads((w/'MANIFEST.json').read_text());done=[]
for j in m['jobs']:
 b=w/'jobs'/j['name']
 for d in b.glob('attempt*'):
  if (d/'STARTED.json').exists() and not (d/'LAUNCH_LEASE.json').exists():(d/'LAUNCH_LEASE.json').write_text(json.dumps(dict(host=j['assigned_host'],adopted=True)))
 c=Path(j['root'])/'runtime'/j['task']/'COMPLETE.json'
 if c.exists() and json.loads(c.read_text()).get('complete'):
  ex=[json.loads(p.read_text()) for p in b.glob('attempt*/EXIT.json')]
  if any(x.get('returncode')==0 for x in ex):
   (b/'TERMINAL.json').write_text(json.dumps(dict(status='COMPLETE',host=j['assigned_host'],root=j['root'],task=j['task'],utc=time.time(),validated_original_exit=True)));done.append(j['name'])
print(json.dumps(dict(complete=done)))
"""%str(S))
for host in ['h20-1','h20-3']:
 remote(host,"""import subprocess,json;from pathlib import Path
w=Path(%r);n=w/'nodes'/%r
with (n/'repair_restart.log').open('a') as log:p=subprocess.Popen(['python3','-B','-u',%r,'--supervise'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(supervisor=p.pid)))
"""%(str(S),host,str(E/'eval/h20_scene_backfill_20261106/node.py')))
