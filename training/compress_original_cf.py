"""Finite nice-15/two-thread compression of immutable original CF; no transfer.

Verifies every decompressed tar member against the existing SHA manifest before
publishing a new archive. No original file, training queue or model is changed.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def atomic(p,d):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    source_manifest=ROOT/'transfers/g4_hf_20261024/manifest.json';rows=[r for r in json.loads(source_manifest.read_text())['files'] if r.get('group')=='cf_demos_dev8_ep0_29'];assert len(rows)==4
    for r in rows:
        s=Path(r['source']).stat();assert s.st_size==r['size'] and s.st_mtime_ns==r['mtime_ns'],'Original CF source stat changed'
    if not a.execute:print(json.dumps(dict(status='DRY_RUN',files=4,raw_bytes=sum(r['size'] for r in rows),transfer_started=False)));return
    assert a.out is not None
    out=a.out.resolve();assert out.is_relative_to(ROOT) and not out.exists();out.mkdir(parents=True)
    os.nice(15);atomic(out/'source_manifest.json',dict(files=rows,original_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest()))
    partial=out/'dev8_ep0_29.tar.zst.partial';final=out/'dev8_ep0_29.tar.zst';log=out/'compression.log'
    tarcmd=['tar','--sort=name','--format=pax','--pax-option=delete=atime,delete=ctime','--mtime=@0','--owner=0','--group=0','--numeric-owner','-C',str(ROOT/'training/cf_demos/dev8_ep0_29'),'-cf','-']+sorted(r['relative'] for r in rows)
    with partial.open('xb') as stream,log.open('x') as errors:
        tar=subprocess.Popen(tarcmd,stdout=subprocess.PIPE,stderr=errors)
        compressor=subprocess.Popen(['zstd','-T2','-3','--long=27','-c'],stdin=tar.stdout,stdout=stream,stderr=errors);tar.stdout.close()
        while compressor.poll() is None:
            atomic(out/'status.json',dict(status='COMPRESSING',heartbeat_utc=now(),pid=os.getpid(),tar_pid=tar.pid,compressor_pid=compressor.pid,compressed_bytes=partial.stat().st_size,raw_bytes=sum(r['size'] for r in rows),transfer_started=False));time.sleep(10)
        tar_code=tar.wait();assert compressor.returncode==0 and tar_code==0,'Compression failed; partial retained'
        stream.flush();os.fsync(stream.fileno())
    expected={r['relative']:r for r in rows};verified=[];decoder=subprocess.Popen(['zstd','-d','-c',str(partial)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=decoder.stdout,mode='r|') as archive:
            for member in archive:
                assert member.isfile() and member.name in expected,'Unexpected tar entry'
                assert member.name not in verified,'Duplicate tar entry'
                h=hashlib.sha256();count=0;last=time.monotonic();f=archive.extractfile(member)
                for block in iter(lambda:f.read(8*1024*1024),b''):
                    h.update(block);count+=len(block)
                    if time.monotonic()-last>10:
                        atomic(out/'status.json',dict(status='VERIFYING_MEMBERS',heartbeat_utc=now(),pid=os.getpid(),member=member.name,hashed_bytes=count,member_bytes=member.size,transfer_started=False));last=time.monotonic()
                assert count==expected[member.name]['size'] and h.hexdigest()==expected[member.name]['sha256'],'Decompressed CF differs from immutable original'
                verified.append(member.name)
        decoder.stdout.close();assert decoder.wait()==0,'Compressed stream checksum failure'
    finally:
        if decoder.poll() is None:decoder.terminate();decoder.wait()
    assert set(verified)==set(expected)
    h=hashlib.sha256()
    with partial.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    os.link(partial,final);partial.unlink()
    result=dict(status='PASS',completed_utc=now(),archive=str(final),archive_bytes=final.stat().st_size,archive_sha256=h.hexdigest(),raw_bytes=sum(r['size'] for r in rows),verified_original_members=verified,source_sha256={r['relative']:r['sha256'] for r in rows},source_files_modified=False,transfer_started=False)
    atomic(out/'verification.json',result);atomic(out/'status.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if '--out' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--out')+1]).resolve()
            if out.is_relative_to(ROOT) and out.is_dir():atomic(out/'status.json',dict(status='FAILED',heartbeat_utc=now(),error=type(error).__name__+': '+str(error),partials_preserved=True,transfer_started=False))
        raise
