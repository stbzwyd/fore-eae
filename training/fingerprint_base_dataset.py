"""Read-only, nice-15/two-CPU source identity manifest for all2500 training episodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT.parent/'20261019_pi05_control_confirmation'


def canonical_sha(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,v):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    base=CONTROL/'official_data/lerobot/fore/robotwin2_clean50x50_official_pi05';order_path=CONTROL/'official_data/order_manifest.json';order=json.loads(order_path.read_text());info=json.loads((base/'meta/info.json').read_text());assert info['total_episodes']==2500 and info['total_frames']==549787
    if not a.execute:print(json.dumps(dict(status='INSPECT',episodes=2500,frames=549787,source=str(base),writes=False)));return
    out=a.out.resolve();assert out.is_relative_to(ROOT) and not out.exists();out.parent.mkdir(parents=True,exist_ok=True)
    lock=out.with_name(out.name+'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.nice(15);allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[-2:]));os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    import pyarrow as pa
    import base_dataset_identity as identity
    pa.set_cpu_count(1)
    def jsonl(name):return [json.loads(line) for line in (base/'meta'/name).read_text().splitlines() if line]
    episodes=jsonl('episodes.jsonl');stats=jsonl('episodes_stats.jsonl');tasks=jsonl('tasks.jsonl');assert len(episodes)==len(stats)==2500
    encoder_sha=hashlib.sha256(Path(identity.__file__).read_bytes()).hexdigest();order_sha=hashlib.sha256(order_path.read_bytes()).hexdigest();offsets=[];offset=0
    for i,e in enumerate(episodes):
        assert e['episode_index']==i and e['tasks']==[order['episodes'][i]['instruction']]
        offsets.append(offset);offset+=e['length']
    assert offset==549787
    def work(i):
        path=base/info['data_path'].format(episode_chunk=i//info['chunks_size'],episode_index=i);before=path.stat();data=path.read_bytes();after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        return dict(episode_index=i,frames=episodes[i]['length'],frame_start=offsets[i],instruction=order['episodes'][i]['instruction'],content_sha256=identity.content_sha(io.BytesIO(data)),file_sha256=hashlib.sha256(data).hexdigest(),file_bytes=len(data),episode_metadata_sha256=canonical_sha(episodes[i]),episode_stats_sha256=canonical_sha(stats[i]))
    rows={};status=out.with_name(out.name+'.status.json')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(work,i):i for i in range(2500)}
        for f in as_completed(futures):
            row=f.result();rows[row['episode_index']]=row
            if len(rows)%10==0:atomic(status,dict(status='FINGERPRINTING',heartbeat_utc=dt.datetime.now(dt.timezone.utc).isoformat(),pid=os.getpid(),completed=len(rows),expected=2500))
            if len(rows)%100==0:atomic(out.with_name(out.name+'.partial'),dict(complete=False,episodes=[rows[i] for i in sorted(rows)]))
    result=dict(protocol='robotwin_dataset_identity_manifest_v1',status='PASS',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source_dataset=str(base),source_order_sha256=order_sha,encoder_sha256=encoder_sha,episodes=[rows[i] for i in range(2500)],num_episodes=2500,num_frames=549787,info_metadata_sha256=canonical_sha(info),tasks_metadata_sha256=canonical_sha(tasks),info=info,cpu_affinity=sorted(os.sched_getaffinity(0)),source_modified=False)
    atomic(out,result);atomic(status,dict(status='PASS',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),pid=os.getpid(),manifest=str(out),manifest_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),completed=2500,expected=2500));print(json.dumps(dict(status='PASS',manifest=str(out))))


if __name__=='__main__':main()
