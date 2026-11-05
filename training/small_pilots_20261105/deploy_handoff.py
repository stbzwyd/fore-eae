"""Sync the small pilot receiver/services, adopt H20 GPU jobs, start CPU watch."""
from pathlib import Path
import base64
import hashlib
import json
import os
import shlex
import subprocess
import time
import zlib

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'handoff_runtime'
REMOTE='/home/yandong.wang/.local/bin/fore-remote'
WORK.mkdir(parents=True,exist_ok=True)

def run_remote(argv,purpose='status',timeout=60):
    p=subprocess.run([REMOTE,'h20-4','--purpose',purpose,'--command',shlex.join(argv)],
                     capture_output=True,text=True,timeout=timeout)
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    return json.loads(p.stdout)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

files=[str(p.relative_to(ROOT)) for p in HERE.glob('*.py')]
files+=['eval/craft_h20_20261101/controller_r2.py','eval/craft_h20_20261101/launch_h204_r2.py',
 'transfers/craft_20261101/handoff.py','training/eae_config.py',
 'training/loss_variants/craft_model_20261031.py','training/loss_variants/craft_memory_20261101.py',
 'training/loss_variants/craft_scoring_repair_20261101.py',
 'training/craft_20261101_objective_fix/craft_objective_model_20261101.py']
for name in ['eval/gpu_pool_20261104/status.py','eval/gpu_pool_20261104/README.md']:
    if (ROOT/name).exists():files.append(name)
dependencies=['eval/eae_serve.py',
 'eval/craft_h20_20261101/openpi_snapshot/src/openpi/models/pi0.py',
 'eval/craft_h20_20261101/openpi_snapshot/src/openpi/models/gemma.py',
 'eval/craft_h20_20261101/openpi_snapshot/src/openpi/models/pi0_config.py',
 'eval/craft_h20_20261101/openpi_snapshot/src/openpi/training/config.py']
payload={name:base64.b64encode((ROOT/name).read_bytes()).decode() for name in files}
expected={name:digest(ROOT/name) for name in files+dependencies}
packed=base64.b64encode(zlib.compress(json.dumps(payload).encode(),9)).decode()
script='''import pathlib,json,base64,hashlib,os,datetime,zlib
payload=json.loads(zlib.decompress(base64.b64decode(PAYLOAD)));expected=json.loads(EXPECTED);dependencies=json.loads(DEPENDENCIES)
roots=[pathlib.Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae'),pathlib.Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')]
out=[];mismatch=[]
for root in roots:
 for name,data in payload.items():
  p=root/name;p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.pilot_deploy.tmp')
  temp.write_bytes(base64.b64decode(data));os.replace(temp,p)
  actual=hashlib.sha256(p.read_bytes()).hexdigest();assert actual==expected[name]
  out.append(dict(path=str(p),sha256=actual))
 for name in dependencies if str(root).startswith('/home/') else []:
  p=root/name;actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
  if actual!=expected[name]:mismatch.append(dict(path=str(p),actual=actual,expected=expected[name]))
print(json.dumps(dict(status='PASS' if not mismatch else 'DEPENDENCY_MISMATCH',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=out,mismatches=mismatch)))
'''.replace('PAYLOAD',repr(packed)).replace('EXPECTED',repr(json.dumps(expected))).replace('DEPENDENCIES',repr(json.dumps(dependencies)))
result=run_remote(['/usr/bin/python3','-B','-c',script],'deploy')
(WORK/'DEPLOY.json').write_text(json.dumps(result,indent=2)+'\n')
if result['mismatches']:raise RuntimeError(json.dumps(result['mismatches']))
ping=run_remote(['/usr/bin/python3','-B',str(ROOT/'training/small_pilots_20261105/handoff.py'),
                 '--receive','--request','{"action":"ping"}'])
assert ping['ok']
(WORK/'RECEIVER_PING.json').write_text(json.dumps(ping,indent=2)+'\n')
print(json.dumps(dict(status='SOURCE_DEPLOYED',files=len(files),receiver=ping)))
