"""Compress a frozen four-file CF variant and verify its complete decoded bytes.

Default is read-only. This never starts a transfer or changes the source dataset.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
NAMES={'images.npy','state.npy','segments.json','summary.json'}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def atomic(p,v):
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def compress(source,out):
    source=source.resolve();out=out.resolve()
    assert source.is_relative_to(ROOT/'training/cf_demos') and out.is_relative_to(ROOT/'transfers')
    manifest=source/'sha256_manifest.json';expected=json.loads(manifest.read_text())
    assert expected['protocol']=='motion_dataset_integrity_v1' and set(expected['files'])==NAMES
    frozen={n:(source/n).stat() for n in NAMES}
    for n,s in frozen.items():assert s.st_size==expected['files'][n]['bytes']
    assert not out.exists();out.mkdir(parents=True);os.nice(15)
    atomic(out/'source_manifest.json',dict(source=str(source),manifest_sha256=digest(manifest),files=expected['files']))
    partial=out/'data.tar.zst.partial';final=out/'data.tar.zst'
    command=['tar','--sort=name','--format=pax','--pax-option=delete=atime,delete=ctime','--mtime=@0','--owner=0','--group=0','--numeric-owner','-C',str(source),'-cf','-']+sorted(NAMES)
    with partial.open('xb') as stream,(out/'compression.log').open('x') as errors:
        tar=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors)
        zstd=subprocess.Popen(['zstd','-T2','-3','--long=27','-c'],stdin=tar.stdout,stdout=stream,stderr=errors);tar.stdout.close()
        while zstd.poll() is None:
            atomic(out/'status.json',dict(status='COMPRESSING',heartbeat_utc=now(),pid=os.getpid(),bytes=partial.stat().st_size,transfer_started=False));time.sleep(10)
        assert tar.wait()==0 and zstd.returncode==0,'Compression failed; preserve partial'
        stream.flush();os.fsync(stream.fileno())
    seen=set();decoder=subprocess.Popen(['zstd','-d','-c',str(partial)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=decoder.stdout,mode='r|') as archive:
            for member in archive:
                assert member.isfile() and member.name in NAMES and member.name not in seen,'Unexpected tar member'
                h=hashlib.sha256();count=0;last=time.monotonic()
                with archive.extractfile(member) as f:
                    for b in iter(lambda:f.read(8*1024*1024),b''):
                        h.update(b);count+=len(b)
                        if time.monotonic()-last>10:
                            atomic(out/'status.json',dict(status='VERIFYING_MEMBERS',heartbeat_utc=now(),pid=os.getpid(),member=member.name,bytes=count,transfer_started=False));last=time.monotonic()
                assert count==expected['files'][member.name]['bytes'] and h.hexdigest()==expected['files'][member.name]['sha256'],'Decoded CF file differs'
                seen.add(member.name)
        decoder.stdout.close();assert decoder.wait()==0,'Compressed stream failed'
    finally:
        if decoder.poll() is None:decoder.terminate();decoder.wait()
    assert seen==NAMES
    for n,s in frozen.items():
        current=(source/n).stat();assert (current.st_size,current.st_mtime_ns)==(s.st_size,s.st_mtime_ns),'Source changed while archiving'
    archive_sha=digest(partial);os.link(partial,final);partial.unlink()
    result=dict(status='PASS',completed_utc=now(),archive=str(final),archive_bytes=final.stat().st_size,archive_sha256=archive_sha,raw_bytes=sum(x['bytes'] for x in expected['files'].values()),verified_original_members=sorted(seen),source_sha256={n:expected['files'][n]['sha256'] for n in NAMES},source_bytes={n:expected['files'][n]['bytes'] for n in NAMES},source_manifest_sha256=digest(manifest),source_files_modified=False,transfer_started=False)
    atomic(out/'verification.json',result);atomic(out/'status.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps(dict(status='PLAN',source=str(a.source),out=str(a.out),transfer_started=False)));return
    print(json.dumps(compress(a.source,a.out),indent=2))


if __name__=='__main__':main()
