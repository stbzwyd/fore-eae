"""H20-local approved cmdchan queue, durable children and shared /data outputs."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

SOURCE = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
HERE = Path(__file__).resolve().parent
RUN = SHARED/'validation/cmdchan_execution_20261103'
PY = '/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
WRAPPER = SHARED/'transfers/h20_shared_routes_20261103/cmdchan_shared_launch.py'
CF = SHARED/'training/cf_demos/dev8_ep0_29_plus_motion_20261026'
EXPECTED = {
 'cmdchan_data.py':'05958edbfd7da240b978fa9dbba1e34105a0f60978c99ecefb3bde323f529242',
 'cmdchan_launch.py':'9a353256f9265a9c414dda5f49da68e4a028c1bb45817def16a34c53aded2efb',
 'cmdchan_model.py':'064cfc3f807aa593b9f6fe78ca0d3e288f48a8cc65e2981bd5d990350c89d27f',
 'cmdchan_serve.py':'d153371e792bb1a2ab9913459e9e5003b0b4486535af4da4cccae69d672dc274',
 'smoke_cmdchan.py':'81e8dce0db292ef94adee2d7ea8571fefb3652bb5ac5695fd1a8624c5ec72072',
}


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def write(p, data):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(p)


def identity(pid):
    try:
        parts=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
        return {'pid':pid,'start_ticks':int(parts[19]),'state':parts[0]}
    except (FileNotFoundError,ProcessLookupError): return None


def alive(owner):
    current=identity(owner['pid'])
    return current and current['start_ticks']==owner['start_ticks'] and current['state']!='Z'


def gpu_snapshot():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(a):{'memory_mib':int(b),'utilization':int(c)} for a,b,c in (line.split(',') for line in out.splitlines())}


def gpu_free(cards):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    mapping={b.strip():int(a) for a,b in (x.split(',') for x in rows.splitlines())}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    busy=[x for x in apps.splitlines() if mapping.get(x.split(',')[0].strip()) in cards]
    return not busy


def state(status, **kw): write(RUN/'STATE.json',dict(status=status,utc=now(),owner=identity(os.getpid()),**kw))


def child(job):
    spec=read(job/'SPEC.json'); env=os.environ.copy(); env.update(spec['env'])
    with (job/'train.log').open('ab',buffering=0) as log:
        p=subprocess.Popen(spec['command'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=RUN)
        write(job/'TRAINER_PID.json',dict(identity(p.pid),argv=spec['command']))
        rc=p.wait()
    write(job/'EXIT.json',dict(returncode=rc,utc=now(),pid=p.pid))
    return rc


def start(name, command, cards=(), cpu=False):
    link=RUN/'jobs'/name/'CURRENT.json'
    if link.exists():
        job=Path(read(link)['job'])
        if (job/'EXIT.json').exists(): return job
        if (job/'RUNNER.json').exists() and alive(read(job/'RUNNER.json')): return job
        raise RuntimeError(f'Orphan stage {name}; retain record and inspect before retry')
    while cards and not gpu_free(cards):
        state('WAIT_GPU',stage=name,cards=cards);time.sleep(30)
    job=link.parent/datetime.datetime.now(datetime.timezone.utc).strftime('attempt_%Y%m%dT%H%M%SZ')
    job.mkdir(parents=True,exist_ok=False)
    env=dict(CUDA_VISIBLE_DEVICES=','.join(map(str,cards)),OMP_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1',
             JAX_COMPILATION_CACHE_DIR=str(SHARED/'cache/jax'),TMPDIR=str(SHARED/'tmp'),
             WANDB_DIR=str(SHARED/'cache/wandb'),CMDCHAN_METRICS=str(job/'metrics.jsonl'),
             CMDCHAN_LEROBOT_HOME=str(SHARED/'training/h20_public_base_20261026/lerobot'),
             CMDCHAN_DATASET_CACHE=str(SHARED/'training/h20_public_base_20261026/hf_datasets_cache'))
    if cpu: env['JAX_PLATFORMS']='cpu'
    write(job/'SPEC.json',dict(name=name,command=command,cards=cards,env=env,started_utc=now()))
    runner=subprocess.Popen(['/usr/bin/python3','-B',str(HERE/'queue.py'),'--child',str(job)],stdin=subprocess.DEVNULL,start_new_session=True)
    write(job/'RUNNER.json',identity(runner.pid)); write(link,dict(job=str(job)))
    return job


def metrics(job):
    p=job/'metrics.jsonl'
    if not p.exists(): return []
    result=[]
    for line in p.read_text().splitlines():
        try: result.append(json.loads(line))
        except json.JSONDecodeError: pass
    return result


def wait(jobs):
    peaks={}; starts={}
    while True:
        pending=[]; snapshot=gpu_snapshot()
        for job in jobs:
            spec=read(job/'SPEC.json'); rows=metrics(job)
            for card in spec['cards']: peaks[str(card)]=max(peaks.get(str(card),0),snapshot[card]['memory_mib'])
            if rows:
                starts[str(job)]=rows[0]['epoch']
                write(job/'LATEST_METRICS.json',rows[-1])
                if spec['name']=='formal_channel' and any(r['step'] is not None and r['step']>=1000 for r in rows):
                    note=RUN/'CHANNEL_1000_REVIEW.json'
                    if not note.exists(): write(note,dict(status='REVIEW_REQUESTED_CONTINUE_APPROVED_RUN',row=next(r for r in rows if r['step'] is not None and r['step']>=1000),job=str(job),note='No automatic LR/lambda changes; Claude decision required'))
            if not (job/'EXIT.json').exists():
                if not alive(read(job/'RUNNER.json')): raise RuntimeError(f'Runner died without exit record: {job}')
                pending.append(str(job))
            write(job/'RESOURCE.json',dict(utc=now(),gpu_peaks_mib={str(c):peaks.get(str(c),0) for c in spec['cards']},
                first_metric_epoch=rows[0]['epoch'] if rows else None,last_metric=rows[-1] if rows else None,
                seconds_per_logged_step=((rows[-1]['epoch']-rows[0]['epoch'])/(rows[-1]['step']-rows[0]['step']) if len(rows)>1 and rows[-1]['step']>rows[0]['step'] else None)))
        state('RUNNING' if pending else 'STAGE_ENDED',jobs=[str(j) for j in jobs],pending=pending,gpu=snapshot)
        if not pending: return [read(j/'EXIT.json')['returncode'] for j in jobs]
        time.sleep(20)


def ensure_exit(job):
    rc=wait([job])[0]
    if rc: raise RuntimeError(f'Stage failed rc={rc}: {job}')


def command(arm, smoke=0, fsdp=None):
    cmd=[PY,'-u','-B',str(HERE/'entry.py'),str(WRAPPER),'--arm',arm,'--mode','train']
    if smoke: cmd += ['--smoke-steps',str(smoke)]
    if fsdp: cmd += ['--fsdp-devices',str(fsdp)]
    return cmd


def check_smoke(job, channel=False):
    rows=metrics(job)
    if not rows or rows[-1]['step']!=19: raise RuntimeError('20-step smoke lacks final step19 metrics')
    if channel:
        first=rows[0]['metrics'];last=rows[-1]['metrics']
        if first['cc_pres_delta2']!=0 or not math.isclose(first['cc_fit'],first['cc_base_fit'],rel_tol=1e-5,abs_tol=1e-8):
            raise RuntimeError('Channel zero-init smoke metrics mismatch')
        if not last['cc_branch_delta2']>first['cc_branch_delta2'] or not last['cc_branch_delta2']>0:
            raise RuntimeError('Channel branch delta did not increase in the approved smoke')
    write(job/'ACCEPTANCE.json',dict(status='PASS',first=rows[0],last=rows[-1]))


def json_objects(text):
    decoder=json.JSONDecoder()
    for i,c in enumerate(text):
        if c=='{':
            try: yield decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError: pass


def numeric_identity_decision(identity_out):
    """Accept only this recorded engineering exception; keep the failed test failed."""
    path=RUN/'NUMERIC_IDENTITY_DECISION.json'
    decision=read(path)
    if decision.get('status')!='WARN_PROCEED_SMOKE' or decision.get('source_sha256')!=EXPECTED:
        raise RuntimeError('No applicable numerical-identity continuation decision')
    if hashlib.sha256(identity_out.read_bytes()).hexdigest()!=decision['original_identity_sha256']:
        raise RuntimeError('Numerical decision belongs to another identity attempt')
    for record in decision['diagnostics']:
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:
            raise RuntimeError('Numerical diagnostic receipt changed')
    return dict(status='WARN_PROCEED',identity_passed=False,decision=str(path),
                decision_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                note='Exact-equality FAIL retained; only the recorded zero-delta compiler discrepancy is nonblocking.')


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    for d in ['tmp','cache/jax','cache/wandb']: (SHARED/d).mkdir(parents=True,exist_ok=True)
    lock=(RUN/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (RUN/'COMPLETE.json').exists(): return
    try:
        receipt=read(SHARED/'transfers/h20_shared_data_20261103/VERIFIED.json')
        if receipt.get('status')!='COMPLETE' or not receipt.get('verified'): raise RuntimeError('Shared data copy not verified')
        actual={n:hashlib.sha256((SOURCE/'training/cmdchan_20261103'/n).read_bytes()).hexdigest() for n in EXPECTED}
        if actual!=EXPECTED: raise RuntimeError('Reviewed source SHA mismatch')
        write(RUN/'PREPARED.json',dict(utc=now(),host=socket.gethostname(),source_sha256=actual,copy_verified=True))
        plan=start('plan',[PY,'-u','-B',str(WRAPPER),'--arm','channel','--mode','plan'],cpu=True)
        ensure_exit(plan)
        proof=next(x for x in json_objects((plan/'train.log').read_text()) if x.get('status')=='PLAN')
        stats=proof['frame_plan']
        if any(stats.get(k)!=v for k,v in dict(branch_segments=841,branch_frames=4350,preserve_frames=65434).items()): raise RuntimeError('Frame plan mismatch')
        write(plan/'ACCEPTANCE.json',dict(status='PASS',proof=proof))
        identity_out=RUN/'IDENTITY_GPU.json'
        smoke=start('identity',[PY,'-u','-B',str(SOURCE/'training/cmdchan_20261103/smoke_cmdchan.py'),str(identity_out),'c='+str(CF)],cards=[0])
        ensure_exit(smoke); proof=read(identity_out)
        if proof.get('C_identity_real_fm42') is not True or proof.get('C_max_abs_diff')!=0.0:
            write(smoke/'ACCEPTANCE_NUMERIC_WARN.json',dict(numeric_identity_decision(identity_out),proof=proof))
        else:
            write(smoke/'ACCEPTANCE.json',dict(status='PASS',proof=proof))
        channel=start('smoke_channel',command('channel',20),cards=[0]);ensure_exit(channel);check_smoke(channel,True)
        shared=start('smoke_shared4',command('shared',20,4),cards=[4,5,6,7]);rc=wait([shared])[0]
        parallel=True
        if rc:
            log=(shared/'train.log').read_text(errors='replace').lower()
            if not any(x in log for x in ['resource_exhausted','out of memory','cuda_error_out_of_memory']): raise RuntimeError(f'Shared4 failed without OOM: {shared}')
            parallel=False
            shared=start('smoke_shared8',command('shared',20,8),cards=list(range(8)));ensure_exit(shared)
        check_smoke(shared)
        write(RUN/'SMOKES_PASSED.json',dict(utc=now(),parallel=parallel,channel=str(channel),shared=str(shared)))
        formal_channel=start('formal_channel',command('channel'),cards=[0])
        if parallel:
            formal_shared=start('formal_shared',command('shared',fsdp=4),cards=[4,5,6,7]);rcs=wait([formal_channel,formal_shared])
        else:
            ensure_exit(formal_channel)
            formal_shared=start('formal_shared',command('shared',fsdp=8),cards=list(range(8)));rcs=wait([formal_channel,formal_shared])
        if any(rcs): raise RuntimeError(f'Formal child failed: {rcs}')
        for arm in ['channel','shared']:
            p=SHARED/'checkpoints/pi05_aloha_full_base'/f'cmdchan_20261103_{arm}_s42/3000/params'
            if not p.is_dir(): raise RuntimeError(f'Final checkpoint missing: {p}')
        write(RUN/'COMPLETE.json',dict(status='COMPLETE',utc=now(),formal=[str(formal_channel),str(formal_shared)]));state('COMPLETE')
    except BaseException:
        state('FAILED',error=traceback.format_exc());raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.child: raise SystemExit(child(a.child))
    if a.run: run()
    else: p.error('Specify --run or --child')
