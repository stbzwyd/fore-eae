"""Import a pinned opaque CF bundle into a new training directory.

No extraction uses tar paths. Exactly four ordinary files are permitted, each is
hashed during writing, and DATA_READY is published only after structural checks.
Failed attempts remain separate; an existing unknown target is never replaced.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
NAMES={'images.npy','state.npy','segments.json','summary.json'}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)


def extract_verified(stream,destination,expected,progress=lambda **_:None):
    """Never trust member paths, lengths, type, multiplicity or compression CRC."""
    assert set(expected)==NAMES;seen=set()
    with tarfile.open(fileobj=stream,mode='r|') as archive:
        for member in archive:
            assert member.name in NAMES and member.name not in seen,'Unknown/duplicate archive member'
            assert member.isfile() and not member.issym() and not member.islnk(),'Only regular files accepted'
            row=expected[member.name];assert member.size==row['bytes'],'Archive member length differs'
            destination.mkdir(parents=True,exist_ok=True);target=destination/member.name
            h=hashlib.sha256();count=0;last=time.monotonic()
            with archive.extractfile(member) as source,target.open('xb') as output:
                for b in iter(lambda:source.read(8*1024*1024),b''):
                    output.write(b);count+=len(b);h.update(b)
                    if time.monotonic()-last>10:progress(member=member.name,member_bytes=count);last=time.monotonic()
                output.flush();os.fsync(output.fileno())
            assert count==row['bytes'] and h.hexdigest()==row['sha256'],'Raw CF content SHA differs'
            seen.add(member.name);progress(member=member.name,member_bytes=count,member_verified=True)
    assert seen==NAMES,'Incomplete archive'


def validate_dataset(destination,descriptor):
    import numpy as np
    frames=descriptor['frames'];segments=descriptor['segments']
    state=np.load(destination/'state.npy',mmap_mode='r',allow_pickle=False)
    images=np.load(destination/'images.npy',mmap_mode='r',allow_pickle=False)
    assert state.shape==(frames,14) and state.dtype==np.float32
    assert images.shape==(frames,3,240,320,3) and images.dtype==np.uint8
    rows=json.loads((destination/'segments.json').read_text());assert len(rows)==segments
    cursor=0
    for row in rows:
        assert row['lo']==cursor and cursor<row['hi']<=frames;cursor=row['hi']
        assert isinstance(row['caption'],str) and row['caption']
        if descriptor['data_id']=='cf_motion_only_20261026':
            assert row['split']=='train' and row['seed']>=200000 and row['variant'] in ('motion_true','motion_alternative')
    assert cursor==frames
    summary=json.loads((destination/'summary.json').read_text());assert summary['frames']==frames and summary['segments']==segments
    if descriptor['data_id']=='cf_motion_only_20261026':assert summary['train_only'] is True and summary['motion_pairs']==55
    return dict(frames=frames,segments=segments,state_dtype=str(state.dtype),images_dtype=str(images.dtype))


def import_archive(archive,verification,descriptor,out,status,decoder_program):
    archive=archive.resolve();out=out.resolve();expected=descriptor['files']
    assert descriptor['data_id'] in ('cf_base_dev8_ep0_29_20261026','cf_motion_only_20261026') and set(expected)==NAMES
    assert out.is_relative_to(ROOT/'training/cf_demos') and out!=ROOT/'training/cf_demos'
    out.parent.mkdir(parents=True,exist_ok=True);lock=(out.parent/(out.name+'.import.lock')).open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=json.loads(verification.read_text());assert receipt['status']=='PASS'
    assert digest(verification)==descriptor['verification_sha256'],'Verification receipt changed'
    assert receipt['archive_sha256']==descriptor['archive_sha256'] and archive.stat().st_size==descriptor['archive_bytes']
    assert digest(decoder_program)==descriptor['decoder_sha256'],'Pinned decoder binary changed'
    assert set(receipt['source_sha256'])==NAMES and all(receipt['source_sha256'][n]==expected[n]['sha256'] for n in NAMES)
    atomic(status,dict(status='VERIFYING_ARCHIVE',heartbeat_utc=now(),pid=os.getpid(),training_started=False))
    assert digest(archive)==descriptor['archive_sha256'],'Archive SHA differs'
    if out.exists():
        ready=out/'DATA_READY.json';assert ready.exists(),'Unknown existing dataset target preserved'
        existing=json.loads(ready.read_text());assert existing['status']=='PASS' and existing['data_id']==descriptor['data_id'] and existing['archive_sha256']==descriptor['archive_sha256']
        for n,row in expected.items():assert (out/n).stat().st_size==row['bytes'] and digest(out/n)==row['sha256'],'Existing dataset was altered'
        validate_dataset(out,descriptor);atomic(status,dict(status='COMPLETE_ALREADY_VERIFIED',heartbeat_utc=now(),dataset=str(out)));return existing
    for p in (Path('/data'),out.parent):
        s=os.statvfs(p);assert s.f_bavail*s.f_frsize>=150*1024**3,'Disk reserve below150GiB'
    attempt=out.parent/('import_'+out.name+'_'+uuid.uuid4().hex);attempt.mkdir()
    atomic(attempt/'import_provenance.json',dict(descriptor=descriptor,archive=str(archive),verification=str(verification),created_utc=now()))
    def progress(**v):atomic(status,dict(status='EXTRACTING',heartbeat_utc=now(),pid=os.getpid(),attempt=str(attempt),training_started=False,**v))
    decoder=subprocess.Popen([str(decoder_program),'-d','-c',str(archive)],stdout=subprocess.PIPE,stderr=(attempt/'decoder.log').open('x'))
    try:
        extract_verified(decoder.stdout,attempt,expected,progress);decoder.stdout.close();assert decoder.wait()==0,'Decoder checksum failure'
    finally:
        if decoder.poll() is None:decoder.terminate();decoder.wait()
    proof=validate_dataset(attempt,descriptor)
    manifest=attempt/'sha256_manifest.json';atomic(manifest,dict(protocol='motion_dataset_integrity_v1',created_utc=now(),files=expected,training_started=False))
    result=dict(protocol='cf_data_ready_v1',status='PASS',verified=True,data_id=descriptor['data_id'],completed_utc=now(),dataset_root=str(out),archive_sha256=descriptor['archive_sha256'],source_verification_sha256=descriptor['verification_sha256'],files=expected,**proof,source_manifest_sha256=digest(manifest),training_started=False,original_dataset_modified=False)
    atomic(attempt/'DATA_READY.json',result);os.rename(attempt,out)
    atomic(status,dict(status='COMPLETE',heartbeat_utc=now(),pid=os.getpid(),dataset=str(out),data_ready_sha256=digest(out/'DATA_READY.json'),training_started=False));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--verification',type=Path,required=True);p.add_argument('--descriptor',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--status',type=Path,required=True);p.add_argument('--decoder',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps(dict(status='PLAN',out=str(a.out),writes=False)));return
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[-2:]));os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    try:print(json.dumps(import_archive(a.archive,a.verification,json.loads(a.descriptor.read_text()),a.out,a.status,a.decoder),indent=2))
    except BaseException as error:
        atomic(a.status,dict(status='REVIEW_REQUIRED',heartbeat_utc=now(),pid=os.getpid(),error=type(error).__name__+': '+str(error),partials_preserved=True,training_started=False));raise


if __name__=='__main__':main()
