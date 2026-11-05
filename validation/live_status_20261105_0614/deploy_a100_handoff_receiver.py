from pathlib import Path
import base64,json,zlib,shlex,subprocess
E=Path(__file__).resolve().parents[2];D=Path(__file__).resolve().parent
names=['training/small_pilots_20261105/a100_handoff.py','training/small_pilots_20261105/external_assignment.py','transfers/craft_20261101/handoff.py']
files={n:base64.b64encode((E/n).read_bytes()).decode()for n in names}
script='''from pathlib import Path
import json,zlib,sys,base64,os,hashlib,datetime
os.umask(0);E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');files=json.loads(zlib.decompress(sys.stdin.buffer.read()));result=[]
for name,encoded in files.items():
 p=E/name;b=base64.b64decode(encoded)
 if name.startswith('transfers/') and p.exists() and p.read_bytes()!=b:raise RuntimeError('Refuse overwrite frozen transport')
 if not p.exists() or p.read_bytes()!=b:
  p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.handoff.tmp');t.write_bytes(b);t.replace(p)
 result.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
print(json.dumps({'status':'RECEIVER_DEPLOYED','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':result,'gpu_started':False}))
'''
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy','--command',shlex.join(['/usr/bin/python3','-B','-c',script])],input=zlib.compress(json.dumps(files).encode(),9),capture_output=True,timeout=90)
(D/'A100_HANDOFF_RECEIVER.stderr').write_bytes(r.stderr)
if r.returncode:raise SystemExit((r.stdout+r.stderr).decode())
v=json.loads(r.stdout);(D/'A100_HANDOFF_RECEIVER_DEPLOYED.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
