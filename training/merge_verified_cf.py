"""Locally append verified motion-only arrays to verified original CF data.

Frozen A100 combined metadata and all four expected final hashes are checked.
The original legacy sampler/loader remains untouched. No transfer or train.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
NAMES={'images.npy','state.npy','segments.json','summary.json'}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)


def verify_ready(root,data_id):
    receipt=load(root/'DATA_READY.json');assert receipt['status']=='PASS' and receipt['verified'] is True and receipt['data_id']==data_id and set(receipt['files'])==NAMES
    for n,row in receipt['files'].items():assert (root/n).stat().st_size==row['bytes'] and sha(root/n)==row['sha256'],'Parent dataset changed'
    return receipt


def merge(base,motion,out,descriptor,metadata_root,status):
    import numpy as np
    base=base.resolve();motion=motion.resolve();out=out.resolve();metadata_root=metadata_root.resolve()
    assert out.is_relative_to(ROOT/'training/cf_demos') and out not in (base,motion)
    lock=(out.parent/(out.name+'.merge.lock')).open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for r in (base,motion,metadata_root):assert r.is_relative_to(ROOT)
    original=verify_ready(base,'cf_base_dev8_ep0_29_20261026');added=verify_ready(motion,'cf_motion_only_20261026')
    assert original['frames']==73955 and original['segments']==1517 and added['frames']==descriptor['motion_frames']
    assert descriptor['frames']==original['frames']+added['frames'] and descriptor['segments']==original['segments']+added['segments']
    assert set(descriptor['files'])==NAMES
    if out.exists():
        r=load(out/'DATA_READY.json');assert r['status']=='PASS' and r['verified'] is True and r['files']==descriptor['files']
        for n,row in r['files'].items():assert sha(out/n)==row['sha256'] and (out/n).stat().st_size==row['bytes']
        atomic(status,dict(status='COMPLETE_ALREADY_VERIFIED',heartbeat_utc=now(),dataset=str(out)));return r
    for p in (Path('/data'),out.parent):
        s=os.statvfs(p);assert s.f_bavail*s.f_frsize>=150*1024**3,'Disk reserve below150GiB'
    frozen={}
    for n in ('segments.json','summary.json'):
        q=metadata_root/n;assert q.stat().st_size==descriptor['files'][n]['bytes'] and sha(q)==descriptor['files'][n]['sha256'];frozen[n]=q.read_bytes()
    segments=load(base/'segments.json');offset=original['frames']
    for old in load(motion/'segments.json'):
        row=dict(old);row['lo']+=offset;row['hi']+=offset;segments.append(row)
    assert segments==json.loads(frozen['segments.json']),'Merged label/offset sequence differs from frozen A100 pack'
    summary=json.loads(frozen['summary.json']);assert summary['train_only'] is True and summary['motion_pairs']==descriptor['positive_pairs'] and summary['frames']==descriptor['frames']
    exposure=metadata_root/'exposure_legacy.json';assert sha(exposure)==descriptor['exposure_audit_sha256'];audit=load(exposure);assert audit['protocol']=='legacy_motion_exposure_v1' and audit['sampler']=='LEGACY_UNCHANGED_FROZEN'
    attempt=out.parent/('merge_'+out.name+'_'+uuid.uuid4().hex);attempt.mkdir()
    images=np.lib.format.open_memmap(attempt/'images.npy',mode='w+',dtype=np.uint8,shape=(descriptor['frames'],3,240,320,3))
    state=np.lib.format.open_memmap(attempt/'state.npy',mode='w+',dtype=np.float32,shape=(descriptor['frames'],14))
    offset=0
    for source in (base,motion):
        src_images=np.load(source/'images.npy',mmap_mode='r',allow_pickle=False);src_state=np.load(source/'state.npy',mmap_mode='r',allow_pickle=False)
        for lo in range(0,len(src_state),128):
            hi=min(lo+128,len(src_state));images[offset+lo:offset+hi]=src_images[lo:hi];state[offset+lo:offset+hi]=src_state[lo:hi]
            atomic(status,dict(status='COPYING_ARRAYS',heartbeat_utc=now(),pid=os.getpid(),source=str(source),frames=offset+hi,total_frames=descriptor['frames'],attempt=str(attempt),training_started=False))
        offset+=len(src_state)
    state.flush();images.flush();del state,images
    for n,b in frozen.items():(attempt/n).write_bytes(b)
    for n,row in descriptor['files'].items():
        atomic(status,dict(status='VERIFYING_MERGED_FILES',heartbeat_utc=now(),pid=os.getpid(),file=n,training_started=False));assert (attempt/n).stat().st_size==row['bytes'] and sha(attempt/n)==row['sha256'],'Merged raw bytes differ from A100 reference'
    atomic(attempt/'sha256_manifest.json',dict(protocol='motion_dataset_integrity_v1',files=descriptor['files'],created_utc=now(),training_started=False))
    parent_sha={str(r):sha(r/'DATA_READY.json') for r in (base,motion)}
    result=dict(protocol='combined_cf_data_ready_v1',status='PASS',verified=True,completed_utc=now(),dataset_root=str(out),frames=descriptor['frames'],segments=descriptor['segments'],positive_pairs=descriptor['positive_pairs'],motion_frames=descriptor['motion_frames'],train_only=True,files=descriptor['files'],parent_ready_sha256=parent_sha,exposure_audit_path=str(exposure),exposure_audit_sha256=descriptor['exposure_audit_sha256'],legacy_sampler_unchanged=True,total_cf_fraction=0.25,training_started=False)
    atomic(attempt/'DATA_READY.json',result);os.rename(attempt,out);atomic(status,dict(status='COMPLETE',heartbeat_utc=now(),dataset=str(out),data_ready_sha256=sha(out/'DATA_READY.json'),training_started=False));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--descriptor',type=Path,required=True);p.add_argument('--metadata-root',type=Path,required=True);p.add_argument('--status',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps(dict(status='PLAN',out=str(a.out),writes=False)));return
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[-2:]));os.nice(max(0,15-os.getpriority(os.PRIO_PROCESS,0)))
    try:print(json.dumps(merge(a.base,a.motion,a.out,load(a.descriptor),a.metadata_root,a.status),indent=2))
    except BaseException as error:
        atomic(a.status,dict(status='REVIEW_REQUIRED',heartbeat_utc=now(),pid=os.getpid(),error=type(error).__name__+': '+str(error),partials_preserved=True,training_started=False));raise


if __name__=='__main__':main()
