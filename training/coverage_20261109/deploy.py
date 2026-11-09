"""Deploy new coverage files over existing authenticated SSH only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REMOTE='/home/yandong.wang/.local/bin/fore-remote'

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='h20-3');p.add_argument('--include-ready',action='store_true');a=p.parse_args()
    files=[]
    for path in HERE.rglob('*'):
        if not path.is_file() or any(x in path.parts for x in ['runtime','__pycache__']):continue
        if path.name=='READY_H20.json' and not a.include_ready:continue
        if path.suffix not in ('.py','.json','.npy','.md','.txt') and 'vendor' not in path.parts:continue
        if path.stat().st_size>50_000_000:raise ValueError('Unexpected large deployment file: '+str(path))
        files.append(path)
    hashes={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for path in files:tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
    program='''import sys,tarfile,io,pathlib,hashlib,json,os
root=pathlib.Path(ROOT_VALUE)
expected=HASH_VALUE
raw=sys.stdin.buffer.read()
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
 for member in archive:
  if member.name not in expected or not member.isfile():raise ValueError(member.name)
  body=archive.extractfile(member).read()
  if hashlib.sha256(body).hexdigest()!=expected[member.name]:raise ValueError('digest '+member.name)
  target=root/member.name;target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists() and target.read_bytes()==body:continue
  tmp=target.with_name(target.name+'.deploy.'+str(os.getpid()))
  tmp.write_bytes(body);tmp.replace(target)
print(json.dumps(dict(status='DEPLOYED',files=len(expected),bytes=len(raw))))
'''.replace('ROOT_VALUE',repr(str(ROOT))).replace('HASH_VALUE',repr(hashes))
    result=subprocess.run([REMOTE,a.host,'--purpose','deploy','--command',shlex.join(['/usr/bin/python3','-c',program])],input=stream.getvalue(),capture_output=True,timeout=180)
    print(result.stdout.decode(),result.stderr.decode());result.check_returncode()
    receipt=dict(host=a.host,files=hashes,result=json.loads(result.stdout),authenticated_connection_only=True)
    (HERE/'DEPLOYED_H20.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':main()
