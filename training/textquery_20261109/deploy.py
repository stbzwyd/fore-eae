"""Deploy only this independent variant to physical H20 shared data storage."""
from pathlib import Path
import hashlib,io,json,os,shlex,subprocess,tarfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
names=['textquery_model.py','launch.py','serve.py','check_cpu.py','check_registration.py','ioq_queue.py',
       'train_runner.py','deploy.py','README.md','CPU_CHECK.json','CONFIG_IOQ_READY.json','REGISTRY.json']
hashes={str((HERE/name).relative_to(ROOT)):hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}
stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w:gz') as archive:
    for name in names:archive.add(HERE/name,arcname=str((HERE/name).relative_to(ROOT)),recursive=False)
program='''from pathlib import Path
import hashlib,sys,tarfile,io,json,os
root=Path(ROOT_VALUE);hashes=HASH_VALUE;os.umask(0)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as archive:
 for member in archive:
  if member.name not in hashes or not member.isfile():raise ValueError(member.name)
  body=archive.extractfile(member).read()
  assert hashlib.sha256(body).hexdigest()==hashes[member.name]
  p=root/member.name;p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists() and p.read_bytes()==body:continue
  t=p.with_name(p.name+".deploy."+str(os.getpid()));t.write_bytes(body);t.replace(p)
print(json.dumps(dict(status="DEPLOYED",files=hashes,physical_root=str(root))))
'''.replace('ROOT_VALUE',repr(str(ROOT))).replace('HASH_VALUE',repr(hashes))
result=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-3','--purpose','deploy','--command',
    shlex.join(['/usr/bin/python3','-c',program])],input=stream.getvalue(),capture_output=True,timeout=180)
result.check_returncode();receipt=json.loads(result.stdout)
(HERE/'DEPLOYED_H20.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
