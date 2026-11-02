"""One-shot SHA checked small diagnostic deployment through existing FORE pipe."""
from pathlib import Path
import hashlib,io,json,shlex,subprocess,sys,tarfile,datetime
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
REMOTE=r'''
import hashlib,io,json,sys,tarfile
from pathlib import Path
root=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
raw=sys.stdin.buffer.read();expected=sys.argv[1]
assert hashlib.sha256(raw).hexdigest()==expected,'package SHA mismatch'
archive=tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz')
manifest=json.load(archive.extractfile('MANIFEST.json'))
files=[];conflicts=[]
for name,want in manifest.items():
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    content=archive.extractfile(name).read();assert hashlib.sha256(content).hexdigest()==want
    p=root/name
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=want:conflicts.append(name)
    files.append((p,content))
assert not conflicts,'Refusing to overwrite differing frozen files: '+str(conflicts)
new=[]
for p,content in files:
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(content)
        new.append(str(p.relative_to(root)))
print(json.dumps(dict(status='SHA_DEPLOYED',files=len(files),new=new,package_sha256=expected)))
'''

def main():
    mode=sys.argv[1]
    if mode=='sources':
        proof=json.loads((ROOT/'training/craft_20261101_objective_fix/CPU_ACCEPTANCE.json').read_text())
        paths=[ROOT/x for x in proof['source_sha256'] if x!='code/pi05/src/openpi/models/pi0.py']
        paths.append(HERE/'replica_pi0.py')
        paths += [ROOT/'training/eae_config.py',HERE/'single_update_probe.py',HERE/'replay_two_steps.py',HERE/'h20_runner.py',HERE/'h20_runner_qualified.py',HERE/'replay_qualified.py',HERE/'probe_qualified.py']
    elif mode=='batches':
        receipt=json.loads((HERE/'BATCH_EXPORT.json').read_text())
        paths=[HERE/'BATCH_EXPORT.json']+[Path(r['path']) for r in receipt['batch_receipts']]
    else:raise ValueError(mode)
    paths=sorted(set(paths));manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz',compresslevel=1) as t:
        for p in paths:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
        content=json.dumps(manifest).encode();info=tarfile.TarInfo('MANIFEST.json');info.size=len(content);t.addfile(info,io.BytesIO(content))
    raw=archive.getvalue();sha=hashlib.sha256(raw).hexdigest()
    command=shlex.join(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-c',REMOTE,sha])
    result=subprocess.run([str(Path.home()/'.local/bin/fore-remote'),'h20-3','--purpose','deploy','--command',command],
        input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
    out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode=mode,returncode=result.returncode,
        bytes=len(raw),package_sha256=sha,files=manifest,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace'))
    with (HERE/f'DEPLOY_{mode}_{datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='files'}),flush=True)
    if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':main()
