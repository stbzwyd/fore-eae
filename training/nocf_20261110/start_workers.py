"""Start idempotent R1 workers on H20-2 over an existing authenticated connection."""
import argparse
import shlex
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--host', default='h20-2')
p.add_argument('--slots', type=int, default=2)
a = p.parse_args()
if a.host != 'h20-2':
    raise SystemExit('R1 workers are pinned to h20-2')
code = '''import pathlib,subprocess,os,json,socket
H=pathlib.Path(HERE_VALUE);R=H/'runtime';R.mkdir(parents=True,exist_ok=True)
os.umask(0)
assert socket.gethostname()=='dsw-256309-594799c9bb-hrf9t', socket.gethostname()
for slot in range(SLOT_VALUE):
 d=R/'workers'/socket.gethostname()/str(slot);d.mkdir(parents=True,exist_ok=True)
 old=json.loads((d/'SUPERVISOR.json').read_text()) if (d/'SUPERVISOR.json').exists() else {}
 owner=old.get('owner',{}); alive=False
 try:alive=int(pathlib.Path('/proc',str(owner['pid']),'stat').read_text().rsplit(')',1)[1].split()[19])==owner['start_ticks']
 except (KeyError,OSError,ValueError):pass
 if alive:print(json.dumps(dict(slot=slot,status='EXISTING',owner=owner)));continue
 with (d/'supervisor_console.log').open('a') as out:
  child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(H/'worker.py'),'--supervise','--slot',str(slot)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps(dict(slot=slot,status='STARTED_CONTROLLER',pid=child.pid)))
'''.replace('HERE_VALUE', repr(str(H))).replace('SLOT_VALUE', str(a.slots))
r = subprocess.run(
    ['/home/yandong.wang/.local/bin/fore-remote', a.host, '--purpose', 'deploy', '--command',
     shlex.join(['/usr/bin/python3', '-c', code])],
    capture_output=True, text=True, timeout=50)
print(r.stdout, r.stderr)
r.check_returncode()
