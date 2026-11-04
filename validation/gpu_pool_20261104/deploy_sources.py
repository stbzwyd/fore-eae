"""Deploy only explicit source/config files, preserving pre-existing differences."""
import argparse,base64,gzip,hashlib,json,shlex,subprocess,time
from pathlib import Path
E=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('--deps',action='store_true');p.add_argument('--target-e');p.add_argument('--native',action='store_true');a=p.parse_args()
paths=list((E/'eval/gpu_pool_20261104').glob('*.py'))
if a.deps:
 for s in ['validation/scaleup_20261104/early_eval_queue.py','validation/scaleup_20261104/generate_eval_scenes.py','validation/scaleup_20261104/prepare_eval.py','validation/scaleup_20261104/EVAL_PLAN.json','eval/hard8_20261104/runtime.py','eval/hard8_20261104/generate.py','eval/hard8_20261104/PLAN.json','eval/hard8_20261104/EVAL_PLAN.json','eval/craft_h20_20261101/s43_priority_20261104.py','training/scaleup_20261104/train_runner.py','training/craft_20261031/train_runner.py']:
  paths.append(E/s)
files={str(p.relative_to(E)):p.read_text() for p in paths}
payload=base64.b64encode(gzip.compress(json.dumps(files).encode())).decode()
remote='''import base64,gzip,json,pathlib,hashlib,time
E=pathlib.Path(%r)
files=json.loads(gzip.decompress(base64.b64decode(%r)));rows=[]
for name,content in files.items():
 p=E/name;data=content.encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and p.read_bytes()!=data:
  if not name.startswith('eval/gpu_pool_20261104/'):
   raise RuntimeError('Existing dependency differs; inspect before replacing '+name)
  old=p.with_name(p.name+'.backup.'+str(time.time_ns()));old.write_bytes(p.read_bytes())
 t=p.with_name(p.name+'.deploy.partial');t.write_bytes(data);t.replace(p)
 rows.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(dict(status='DEPLOYED_SOURCES',files=rows)))
'''%(a.target_e or str(E),payload)
cmd=shlex.join(([] if a.native else ['/home/yandong.wang/a100ns.sh'])+['/usr/bin/python3','-c',remote])
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote',a.host,'--purpose','deploy','--command',cmd],text=True,capture_output=True,timeout=50)
out=E/'validation/gpu_pool_20261104'/('deploy_'+a.host+'_'+str(time.time_ns())+'.json')
if r.returncode: print(r.stdout,r.stderr);raise SystemExit(r.returncode)
value=json.loads(r.stdout);out.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(dict(host=a.host,status=value['status'],files=len(value['files']),receipt=str(out))))
