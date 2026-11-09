"""Finite checksum-verified CF chunk receiver, invoked through fore-remote."""
from pathlib import Path
import argparse, fcntl, hashlib, json, os, shutil, sys, time, zlib

H = Path(__file__).resolve().parent
DEST = H.parents[1]/'cf_demos/extra26_s4500000_20261106_v1'
RUNTIME = H/'receiver_runtime'


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    os.umask(0)
    p=argparse.ArgumentParser();p.add_argument('op',choices=['inventory','receive','finalize','ready']);p.add_argument('--metadata',required=True)
    a=p.parse_args();m=json.loads(a.metadata)
    if not str(DEST).startswith('/data/yandong.wang/') or DEST.is_symlink():raise ValueError('Noncanonical physical destination')
    DEST.mkdir(parents=True,exist_ok=True);RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'receiver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if shutil.disk_usage(DEST).free < 150*1024**3:raise RuntimeError('Shared disk below150GiB')
        if a.op=='inventory':
            inventory={}
            for name in m['files']:
                records={}
                for r in (RUNTIME/'chunks'/name).glob('*.json'):
                    v=json.loads(r.read_text());records[str(v['offset'])]=v
                inventory[name]=dict(final_exists=(DEST/name).exists(),chunks=records)
            print(json.dumps(dict(ok=True,inventory=inventory,destination=str(DEST))));return
        if a.op=='ready':
            for name,f in m['files'].items():
                r=json.loads((RUNTIME/'verified'/name).read_text())
                assert r['sha256']==f['sha256'] and (DEST/name).stat().st_size==f['size']
            receipt=dict(status='READY',source=m['source'],destination=str(DEST),files=m['files'],
                         physical_directory=True,all_chunks_and_files_sha256_verified=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            put(H.parent/'DATA_TRANSFER_READY.json',receipt)
            admission_path=H.parent/'READY_H20.json'
            admission=json.loads(admission_path.read_text())
            placement_path=H.parent/'PLACEMENT.json'
            placement=json.loads(placement_path.read_text()) if placement_path.exists() else {}
            for job in ('curveall_20261109_plain_s42','curveall_20261109_bn_s42'):
                if placement.get('jobs',{}).get(job,{}).get('cluster')=='a100':
                    admission['jobs'][job].update(ready=False,
                        reason='Data is now ready; exclusive A100 allocation remains in force',
                        data_ready_receipt=str(H.parent/'DATA_TRANSFER_READY.json'))
                    continue
                admission['jobs'][job].update(ready=True,
                    evidence=['data_manifests/CPU_DATA_CHECK.json source-item equivalence',
                              'DATA_TRANSFER_READY.json all source chunks and full files SHA256 verified'],
                    scope='smoke50 then S1 then main; data newly available on physical shared directory')
                admission['jobs'][job].pop('reason',None)
            put(admission_path,admission)
            print(json.dumps(dict(ok=True,receipt=receipt)));return
        name=m['name']
        if name not in ('images.npy','state.npy','segments.json','summary.json','DATA_READY.json'):raise ValueError(name)
        part=DEST/(name+'.coverage_20261109_partial')
        if a.op=='receive':
            packed=sys.stdin.buffer.read()
            assert len(packed)==m['compressed_size'] and hashlib.sha256(packed).hexdigest()==m['compressed_sha256']
            raw=zlib.decompress(packed)
            assert len(raw)==m['size'] and hashlib.sha256(raw).hexdigest()==m['sha256']
            if (DEST/name).exists():
                with (DEST/name).open('rb') as f:f.seek(m['offset']);actual=f.read(m['size'])
                assert hashlib.sha256(actual).hexdigest()==m['sha256'],'Existing destination differs; preserved'
            else:
                fd=os.open(part,os.O_CREAT|os.O_RDWR,0o664)
                try:
                    os.ftruncate(fd,m['file_size'])
                    assert os.pwrite(fd,raw,m['offset'])==m['size']
                    os.fdatasync(fd)
                finally:os.close(fd)
                with part.open('rb') as f:f.seek(m['offset']);actual=f.read(m['size'])
                assert hashlib.sha256(actual).hexdigest()==m['sha256']
            put(RUNTIME/'chunks'/name/(str(m['offset'])+'.json'),m)
            print(json.dumps(dict(ok=True,sha256=m['sha256'],size=m['size'],offset=m['offset'])));return
        target=DEST/name
        if not target.exists():
            assert part.stat().st_size==m['size'] and sha(part)==m['sha256']
            part.replace(target)
        else:assert target.stat().st_size==m['size'] and sha(target)==m['sha256']
        put(RUNTIME/'verified'/name,m)
        print(json.dumps(dict(ok=True,name=name,sha256=m['sha256'],size=m['size'])))


if __name__=='__main__':main()
