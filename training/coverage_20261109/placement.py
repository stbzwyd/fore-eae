"""One durable cluster assignment for the two curveall runs.

H20 fences both jobs under their actual shared job locks before A100 receives
an acknowledgement. The transfer callback may publish data readiness, but it
cannot override this allocation. No training or GPU process is stopped here.
"""
from pathlib import Path
import argparse, contextlib, datetime, fcntl, hashlib, json, os, shlex, socket, subprocess, sys

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'eval/gpu_pool_20261104'))
import admission as gpu_admission
JOBS=('curveall_20261109_plain_s42','curveall_20261109_bn_s42')
AUTHORIZATION='claude-curveall-on-a100-20261109'
CLI='/home/yandong.wang/.local/bin/fore-remote'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def plan():
    return dict(protocol='coverage_cluster_placement_v1',authorization=AUTHORIZATION,
                jobs={name:dict(cluster='a100',status='WAIT_IDLE_SINGLE_HOST_EIGHT_GPUS',
                               training_started=False,h20_allowed=False) for name in JOBS},
                h20_data_transfer='continue as backup; data readiness alone does not grant a training allocation',
                recipe_unchanged=True)


def fence_h20(expected):
    os.umask(0)
    previous=read(H/'PLACEMENT.json')
    if previous and previous!=expected:raise RuntimeError('Different existing placement; preserved')
    handles=[]
    try:
        for name in JOBS:
            directory=H/'runtime/jobs'/name;directory.mkdir(parents=True,exist_ok=True)
            handle=(directory/'job.lock').open('a');handles.append(handle)
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assigned=read(directory/'ASSIGNED.json')
            if assigned and not assigned.get('external_allocation'):raise RuntimeError('H20 job already assigned: '+name)
            if list((directory/'jobs').glob('*/STARTED.json')) or (directory/'TERMINAL.json').exists():
                raise RuntimeError('H20 already has a training attempt: '+name)
        ready=read(H/'READY_H20.json')
        for name in JOBS:
            ready['jobs'][name].update(ready=False,reason='Exclusive A100 allocation; H20 data transfer is backup only')
            put(H/'runtime/jobs'/name/'ASSIGNED.json',dict(status='EXTERNAL_ALLOCATION_RESERVED',
                host='external:a100_cluster',external_allocation=True,training_started=False,
                authorization=AUTHORIZATION,job=name))
        put(H/'PLACEMENT.json',expected)
        put(H/'READY_H20.json',ready)
        ack=dict(status='H20_FENCED_FOR_A100',jobs=list(JOBS),
                 placement_sha256=hashlib.sha256((H/'PLACEMENT.json').read_bytes()).hexdigest(),
                 h20_job_locks_acquired=True,no_training_attempts=True,
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        put(H/'PLACEMENT_H20_ACK.json',ack)
        return ack
    finally:
        for handle in handles:handle.close()


def establish():
    expected=plan()
    body=Path(__file__).read_bytes();digest=hashlib.sha256(body).hexdigest()
    deployment='import pathlib,sys,hashlib,os;p=pathlib.Path('+repr(str(Path(__file__)))+');b=sys.stdin.buffer.read();assert hashlib.sha256(b).hexdigest()=='+repr(digest)+';os.umask(0);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+".deploy");t.write_bytes(b);t.replace(p)'
    r=subprocess.run([CLI,'h20-3','--purpose','deploy','--command',shlex.join(['python3','-c',deployment])],input=body,capture_output=True,timeout=90)
    if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[-1500:])
    r=subprocess.run([CLI,'h20-3','--purpose','deploy','--command',shlex.join(['python3','-B',str(Path(__file__)),'--fence-h20'])],capture_output=True,text=True,timeout=90)
    if r.returncode:raise RuntimeError(r.stderr[-1500:])
    ack=json.loads(r.stdout)
    if ack['status']!='H20_FENCED_FOR_A100':raise ValueError(ack)
    with (H/'placement.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        previous=read(H/'PLACEMENT.json')
        if previous and previous!=expected:raise RuntimeError('Different local allocation; preserved')
        put(H/'PLACEMENT.json',expected)
        assert hashlib.sha256((H/'PLACEMENT.json').read_bytes()).hexdigest()==ack['placement_sha256']
        put(H/'PLACEMENT_H20_ACK.json',ack)
    print(json.dumps(ack))


def a100_allowed():
    value=read(H/'PLACEMENT.json');ack=read(H/'PLACEMENT_H20_ACK.json')
    if ack.get('status')!='H20_FENCED_FOR_A100':return False
    if hashlib.sha256((H/'PLACEMENT.json').read_bytes()).hexdigest()!=ack['placement_sha256']:return False
    return all(value.get('jobs',{}).get(name,{}).get('cluster')=='a100' for name in JOBS)


def remote_json(host,argv,timeout=60):
    r=subprocess.run([CLI,host,'--purpose','deploy','--command',shlex.join(argv)],capture_output=True,text=True,timeout=timeout)
    if r.returncode:raise RuntimeError(r.stderr[-1500:] or r.stdout[-1500:])
    return json.loads(r.stdout)


def gpu_idle_eight():
    if not gpu_admission.allow_new_work():return False
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
    busy=set(apps.splitlines());cards=[list(map(str.strip,row.split(','))) for row in rows.splitlines()]
    idle=[int(i) for i,u,total,used in cards if u not in busy and int(total)>=70000 and int(used)<=256]
    return sorted(idle)==list(range(8))


def release_h20(value):
    """Second half of a centrally fenced allocation, no GPU process launch."""
    if not gpu_admission.allow_new_work():raise RuntimeError('Host paused for new H20 allocation')
    if any(value['jobs'][j]['cluster']!='h20' for j in JOBS):raise ValueError('Not an H20 placement')
    ready_data=read(H/'DATA_TRANSFER_READY.json')
    if ready_data.get('status')!='READY' or not ready_data.get('all_chunks_and_files_sha256_verified'):
        raise RuntimeError('H20 source data is not fully SHA verified')
    old=read(H/'PLACEMENT.json')
    if old==value:
        return read(H/'PLACEMENT_H20_RELEASE_ACK.json')
    if old!=plan():raise RuntimeError('Unexpected existing H20 allocation; preserved')
    if value['target_hostname']!=socket.gethostname():raise ValueError('Release reached a different H20 host')
    handles=[]
    try:
        for name in JOBS:
            directory=H/'runtime/jobs'/name
            handle=(directory/'job.lock').open('a');handles.append(handle);fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assigned=read(directory/'ASSIGNED.json')
            if not assigned.get('external_allocation') or list((directory/'jobs').glob('*/STARTED.json')):
                raise RuntimeError('Unexpected H20 training attempt: '+name)
        if not gpu_idle_eight():raise RuntimeError('H20 no longer has eight truly idle cards')
        if not gpu_admission.allow_new_work():raise RuntimeError('Host paused before H20 release')
        ready=read(H/'READY_H20.json')
        for name in JOBS:
            directory=H/'runtime/jobs'/name
            # Archive the reservation, which was never a training attempt.
            assigned=directory/'ASSIGNED.json'
            archive=directory/'ASSIGNED.external_a100_reservation.json'
            if not archive.exists():assigned.rename(archive)
            put(assigned,dict(status='HOST_RESERVED_BEFORE_TRAINING',host=value['target_hostname'],
                training_started=False,allocation_transaction=value['transaction'],authorization=AUTHORIZATION))
            ready['jobs'][name].update(ready=True,reason='H20 data and a full idle host became available before A100 allocation',
                evidence=['DATA_TRANSFER_READY.json','PLACEMENT_H20_RELEASE_ACK.json'])
        put(H/'PLACEMENT.json',value)
        ack=dict(status='H20_EXCLUSIVE_RELEASED',transaction=value['transaction'],target_hostname=value['target_hostname'],
                 placement_sha256=hashlib.sha256((H/'PLACEMENT.json').read_bytes()).hexdigest())
        put(H/'PLACEMENT_H20_RELEASE_ACK.json',ack)
        put(H/'READY_H20.json',ready)
        return ack
    finally:
        for handle in handles:handle.close()


def central_fallback():
    """Only the A100-3 coordinator may switch an unstarted batch to ready H20."""
    if socket.gethostname()!='deepx-a100-40g-3':return dict(status='NOT_CENTRAL_COORDINATOR')
    data=read(H/'DATA_TRANSFER_READY.json')
    if data.get('status')!='READY':return dict(status='WAIT_H20_DATA')
    runtime=H/'runtime/a100_curveall';runtime.mkdir(parents=True,exist_ok=True)
    with (H/'placement.lock').open('a') as placement_lock,(runtime/'assignment.lock').open('a') as allocation_lock:
        fcntl.flock(placement_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(allocation_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read(runtime/'BATCH_ASSIGNED.json'):return dict(status='A100_ALREADY_ALLOCATED')
        current=read(H/'PLACEMENT.json')
        if all(current.get('jobs',{}).get(j,{}).get('cluster')=='h20' for j in JOBS):return dict(status='H20_ALREADY_ALLOCATED')
        pending=read(H/'PLACEMENT_PREPARE_H20.json')
        handles=[]
        try:
            for name in JOBS:
                directory=H/'runtime/jobs'/name;directory.mkdir(parents=True,exist_ok=True)
                handle=(directory/'job.lock').open('a');handles.append(handle);fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if list((directory/'jobs').glob('*/STARTED.json')) or (directory/'ASSIGNED.json').exists():
                    return dict(status='A100_ATTEMPT_ALREADY_EXISTS')
            if not pending:
                if current!=plan():raise RuntimeError('Unexpected central allocation')
                candidates=['h20-3','h20-4','h20-1','h20-2'];selected=None
                for host in candidates:
                    if not gpu_admission.decision(host_key=host)['allowed']:continue
                    probe=remote_json(host,['python3','-B',str(Path(__file__)),'--probe-idle'])
                    if probe['idle_eight']:selected=(host,probe['hostname']);break
                if selected is None:return dict(status='WAIT_H20_EIGHT_IDLE_GPUS')
                key,hostname=selected
                value=dict(protocol='coverage_cluster_placement_v1',authorization=AUTHORIZATION,
                    transaction='h20_fallback_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'),
                    target_host_key=key,target_hostname=hostname,
                    jobs={name:dict(cluster='h20',h20_allowed=True,training_started=False) for name in JOBS},
                    recipe_unchanged=True)
                pending=dict(status='PENDING_H20_HANDSHAKE',desired=value)
                put(H/'PLACEMENT_PREPARE_H20.json',pending)
                # This invalidates the old A100 acknowledgement before H20 can
                # be released. A broken RPC therefore cannot create dual runs.
                put(H/'PLACEMENT.json',dict(status='PENDING_H20_HANDSHAKE',transaction=value['transaction'],
                    jobs={name:dict(cluster='h20_pending',h20_allowed=False) for name in JOBS}))
            value=pending['desired']
            if not gpu_admission.decision(host_key=value['target_host_key'])['allowed']:
                return dict(status='WAIT_PENDING_H20_HOST_PAUSED',host=value['target_host_key'])
            ack=remote_json(value['target_host_key'],['python3','-B',str(Path(__file__)),'--release-h20','--value',json.dumps(value)])
            if ack['status']!='H20_EXCLUSIVE_RELEASED':raise RuntimeError(ack)
            put(H/'PLACEMENT.json',value)
            assert hashlib.sha256((H/'PLACEMENT.json').read_bytes()).hexdigest()==ack['placement_sha256']
            put(H/'PLACEMENT_H20_RELEASE_ACK.json',ack)
            return dict(status='H20_EXCLUSIVE_RELEASED',ack=ack)
        finally:
            for handle in handles:handle.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fence-h20',action='store_true');p.add_argument('--establish',action='store_true')
    p.add_argument('--release-h20',action='store_true');p.add_argument('--probe-idle',action='store_true');p.add_argument('--value');a=p.parse_args()
    if a.fence_h20:print(json.dumps(fence_h20(plan())))
    elif a.establish:establish()
    elif a.release_h20:print(json.dumps(release_h20(json.loads(a.value))))
    elif a.probe_idle:print(json.dumps(dict(hostname=socket.gethostname(),idle_eight=gpu_idle_eight())))
    else:print(json.dumps(dict(a100_allowed=a100_allowed(),plan=plan())))
