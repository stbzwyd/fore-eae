"""Deploy only retirement guards through the already authenticated H20 connection."""
import hashlib,io,json,shlex,subprocess,tarfile
from pathlib import Path
E=Path(__file__).resolve().parents[2];O=E/'validation/queue_cleanup_20261111'
files=['eval/queue_cleanup_20261111/RETIREMENTS.json','eval/queue_cleanup_20261111/retirement_policy.py','eval/queue_cleanup_20261111/apply_retirements.py','training/coverage_20261109/worker.py']
expected={f:hashlib.sha256((E/f).read_bytes()).hexdigest() for f in files};buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tar:
 for f in files:tar.add(E/f,arcname=f,recursive=False)
program="""import sys,io,tarfile,pathlib,hashlib,json,os,subprocess
E=pathlib.Path(ROOT);expected=HASHES
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as tar:
 for m in tar:
  assert m.isfile() and m.name in expected
  data=tar.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==expected[m.name]
  p=E/m.name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.retire.'+str(os.getpid()));tmp.write_bytes(data);tmp.replace(p)
subprocess.run(['/usr/bin/python3','-B',str(E/'eval/queue_cleanup_20261111/apply_retirements.py')],check=True)
print(json.dumps(dict(status='H20_SHARED_GUARDS_DEPLOYED',sha256=expected)))
""".replace('ROOT',repr(str(E))).replace('HASHES',repr(expected))
p=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy','--command',shlex.join(['python3','-c',program])],input=buf.getvalue(),capture_output=True,timeout=90)
(O/'H20_DEPLOY_STDOUT.txt').write_bytes(p.stdout);(O/'H20_DEPLOY_STDERR.txt').write_bytes(p.stderr);p.check_returncode()
rows=[json.loads(x) for x in p.stdout.decode().splitlines() if x.startswith('{')]
r=dict(status='PASS_AND_SHARED_H20_APPLIED',files=expected,responses=rows,gpu_signals=0,authentication='existing_fore_remote_only');(O/'H20_DEPLOYED.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
