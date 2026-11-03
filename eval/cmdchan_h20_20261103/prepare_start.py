"""Register the approved matched dev batch and adopt/start its existing supervisor."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

ROOT = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
HERE = Path(__file__).resolve().parent
BATCH = 'h20_cmdchan_dev_20261103'


def read(p): return json.loads(p.read_text())
def save_new(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if read(p) != value: raise RuntimeError('Existing immutable record differs: '+str(p))
    else:
        with p.open('x') as f: json.dump(value, f, indent=2)


def main():
    if socket.gethostname() != 'dsw-256313-7c5577578f-l44qk': raise RuntimeError('H20-4 only')
    templates = read(ROOT/'eval/craft_h20_20261101/TEMPLATES.json')
    complete = read(SHARED/'validation/cmdchan_execution_20261103/COMPLETE.json')
    if complete['status'] != 'COMPLETE': raise RuntimeError('Formal training not complete')
    models = ['fm42', 'channel3000', 'shared3000']; proofs = {}
    for group, arm in [('channel3000','channel'), ('shared3000','shared')]:
        cp = SHARED/'checkpoints/pi05_aloha_full_base'/f'cmdchan_20261103_{arm}_s42/3000'
        for p in [cp/'_CHECKPOINT_METADATA', cp/'params/_METADATA']:
            if not p.is_file(): raise RuntimeError('Missing committed checkpoint: '+str(p))
        paths = [cp/'_CHECKPOINT_METADATA'] + sorted(p for kind in ['params','assets'] for p in (cp/kind).rglob('*') if p.is_file())
        proof = dict(status='PASS', verified=True, checkpoint_dir=str(cp),
                     verification='native successful trainer exit and committed checkpoint metadata, with immutable file-stat inventory',
                     training_completion=str(SHARED/'validation/cmdchan_execution_20261103/COMPLETE.json'),
                     files=[dict(path=str(p.relative_to(cp)), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths])
        dest=HERE/'checkpoint_receipts'/(group+'.json'); save_new(dest,proof); proofs[group]=(cp,dest)
    jobs=[]
    for kind, rep in [('e0',0), ('e0',1), ('e1',0)]:
        for index, group in enumerate(models):
            name=f'cmddev_20261103_{group}_{kind}_r{rep}'
            job=dict(templates[kind]);job.update(name=name,case=group,model_group=group,batch_id=BATCH,
                machine='h20-4',replicate=rep,training_seed=42,panel='dev_odd' if kind=='e0' else 'screen2',
                episodes=list(range(1,20,2)) if kind=='e0' else list(range(20,40)),
                out=str(ROOT/'eval/results'/name),physical_out=str(SHARED/'eval/results'/name),
                schedule_priority=[0 if kind=='e0' else 1,rep,index],port_base=64100+10*len(jobs),
                wait_original_drop15=False,service='channel' if group=='channel3000' else 'plain')
            if group!='fm42':
                cp,proof=proofs[group];job.update(checkpoint=str(cp),checkpoint_layout='native',
                   checkpoint_receipt=str(proof),checkpoint_evidence=[])
            jobs.append(job)
            for suffix in ['', '_retry1', '_retry2']:
                logical=ROOT/'eval/results'/(name+suffix);physical=SHARED/'eval/results'/(name+suffix)
                if os.path.lexists(logical):
                    if logical.resolve()!=physical.resolve():raise RuntimeError('Existing output path is not this shared route')
                else:
                    if physical.exists() and any(physical.iterdir()):raise RuntimeError('Unbound output already contains records')
                    physical.mkdir(parents=True,exist_ok=True);logical.parent.mkdir(parents=True,exist_ok=True);logical.symlink_to(physical,target_is_directory=True)
    registry=dict(batch_id=BATCH,machine='h20-4',sealed=True,original_drop15_gate=[],jobs=jobs,
        protocol='Existing frozen E0 expert panel, odd dev episodes1..19,rep0/rep1,execute25; then screen2 E1 rep0.',
        fresh_matched_fm42=True,test_locked=True,allowed_gpus=[0,3,4,5,6,7])
    save_new(HERE/'REGISTRY.json',registry)
    work=HERE/'runtime';work.mkdir(exist_ok=True)
    keeper=work/'keeper.json'
    if keeper.exists():
        old=read(keeper);p=Path('/proc',str(old.get('pid',-1)),'cmdline')
        if p.exists() and str(HERE/'controller.py').encode() in p.read_bytes():
            print(json.dumps(dict(status='ALREADY_RUNNING',keeper=old,registry=str(HERE/'REGISTRY.json'))));return
    if not (work/'state.json').exists():
        save_new(work/'state.json',dict(jobs={},idle_since={str(g):time.time()-120 for g in registry['allowed_gpus']}))
    log=work/f'keeper_boot_{time.time_ns()}.log'
    with log.open('xb') as f:
        child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'controller.py'),'--supervise'],
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(status='STARTED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=child.pid,
                 registry=str(HERE/'REGISTRY.json'),jobs=len(jobs),e0_jobs=6,e1_jobs=3,log=str(log),shared_root=str(SHARED))
    save_new(HERE/f'STARTED_{child.pid}.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
