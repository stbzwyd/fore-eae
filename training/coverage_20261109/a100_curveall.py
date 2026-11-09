"""A100-first finite dispatcher: one truly idle eight-GPU host, two four-GPU runs.

Allocation is cluster-fenced by placement.py before polling begins. Durable
per-run supervisors inherit GPU/job leases across smoke, S1 and main. No GPU
reservation is made until all eight cards are genuinely free.
"""
from pathlib import Path
import argparse, fcntl, hashlib, json, os, socket, subprocess, sys, time, traceback

H=Path(__file__).resolve().parent;E=H.parents[1]
sys.path.insert(0,str(H))
import placement
import worker as w

HOST=socket.gethostname();KEY=HOST.replace('deepx-a100-40g-','a100-')
R=H/'runtime/a100_curveall'
w.SHARED=E
w.RUNTIME=H/'runtime'
core=w.core
core.progress=w.event


def jobs():
    return [dict(j,manifest=str(H/'data_manifests/curveall.json'))
            for j in w.read(H/'REGISTRY.json')['jobs'] if j['name'] in placement.JOBS]


def snapshot():
    cards,busy,apps=core.gpu_snapshot()
    idle=[g for g in sorted(cards) if cards[g][1] not in busy and int(cards[g][3])<=256 and int(cards[g][2])>=70000]
    return dict(cards=cards,busy_uuids=sorted(busy),idle=idle,compute_apps=apps)


def lock_roots():
    roots=[E/'validation/gpu_pool_20261104/host_gpu_locks'/HOST,
           E/'validation/a100_pool_20261104/locks'/HOST]
    if KEY=='a100-3':roots += [E/'validation',E/'validation/recovery_20261026']
    return roots


def acquire_all():
    handles={g:[] for g in range(8)}
    try:
        if snapshot()['idle']!=list(range(8)):return None
        for g in range(8):
            for root in lock_roots():
                root.mkdir(parents=True,exist_ok=True);handle=(root/f'gpu{g}.lock').open('a');handles[g].append(handle)
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if snapshot()['idle']!=list(range(8)):raise BlockingIOError('GPU changed after lock acquisition')
        return handles
    except BaseException:
        for group in handles.values():
            for handle in group:handle.close()
        return None


def local_checkpoint_event(job):
    directory=H/'runtime/jobs'/job['name']
    if w.read(directory/'jobs/main/TERMINAL.json').get('status')!='COMPLETE':return
    cp=E/'checkpoints/pi05_aloha_full_base'/job['name']/'9000'
    target=E/'transfers/coverage_return_20261109/jobs'/job['name']/'VERIFIED.json'
    if target.exists():return
    for rel in ('params/_METADATA','_CHECKPOINT_METADATA'):
        if not (cp/rel).is_file():raise FileNotFoundError(cp/rel)
    if not (cp/'assets').is_dir():raise FileNotFoundError(cp/'assets')
    inventory={}
    for path in sorted(cp.rglob('*')):
        rel=path.relative_to(cp)
        if 'train_state' in rel.parts or not path.is_file():continue
        if path.is_symlink():raise ValueError('Checkpoint file is a symlink')
        before=path.stat();digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
        after=path.stat()
        assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        inventory[str(rel)]=dict(size=before.st_size,sha256=digest.hexdigest())
    event=dict(status='EVAL_READY',utc=core.utc(),name=job['name'],group=job['group'],checkpoint=str(cp),
        model=job['model'],query_count=job['query_count'],training_seed=job['seed'],stage_steps=9000,total_steps=10000,
        manifest=job['manifest'],panels=job['eval_panels'],held8_locked=False,evaluation_hosts=['a100-1','a100-2','a100-3'],
        source_host=HOST,source_cluster='a100',service=str(H/'serve_coverage.py'),preserves_original_results=True)
    core.atomic(H/'runtime/eval_requests'/f"{job['name']}.json",event)
    core.atomic(target,dict(status='PARAMS_ASSETS_PROMOTED',checkpoint=str(cp),source=str(cp),utc=core.utc(),
        promotion='LOCAL_TRAINING_NO_TRANSFER',verification='Native training completed; physical params/assets SHA256 recorded',
        files=len(inventory),bytes=sum(v['size'] for v in inventory.values()),inventory=inventory,event=event))
    w.event('A100 final checkpoint locally verified; registered evaluations unlocked',job=job['name'],receipt=str(target))


w.checkpoint_event=local_checkpoint_event


def wait_prior(job):
    directory=H/'runtime/jobs'/job['name']
    for stage in ('smoke50','s1','main'):
        d=directory/'jobs'/stage
        if (d/'TERMINAL.json').exists():continue
        started=w.read(d/'STARTED.json')
        while started and core.alive(started.get('owner',{})) and not (d/'EXIT.json').exists():
            core.atomic(directory/'RECOVERY_WAIT.json',dict(status='ADOPTING_DURABLE_TRAINER',stage=stage,utc=core.utc(),owner=started['owner']))
            time.sleep(20)


def job_run(name,gpus,fds):
    job=next(j for j in jobs() if j['name']==name)
    if not placement.a100_allowed():raise RuntimeError('A100 allocation fence is not acknowledged')
    binding=w.read(R/'BATCH_ASSIGNED.json')
    if binding.get('host')!=HOST or binding.get('jobs',{}).get(name)!=gpus:raise RuntimeError('Wrong allocated host/GPU group')
    handles=[os.fdopen(fd,'a',closefd=False) for fd in fds]
    os.environ.pop('COVERAGE_SOURCE_MAP',None);os.environ.pop('COVERAGE_CF_ROOT',None)
    wait_prior(job)
    try:w.execute(job,gpus,handles[:-1],handles[-1])
    except BaseException:
        core.atomic(H/'runtime/jobs'/name/'TERMINAL.json',dict(status='FAILED',utc=core.utc(),host=HOST,error=traceback.format_exc()))
        raise


def job_supervise(name,gpus,fds):
    directory=R/'supervisors'/name;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            terminal=w.read(H/'runtime/jobs'/name/'TERMINAL.json')
            if terminal:
                core.atomic(directory/'CURRENT.json',dict(status=terminal['status'],utc=core.utc(),actual_training_terminal=True));return
            command=['/usr/bin/python3','-B','-u',str(Path(__file__)),'--job-run',name,'--gpus',','.join(map(str,gpus)),'--fds',','.join(map(str,fds))]
            with (directory/f'chain_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(fds))
            while child.poll() is None:
                core.atomic(directory/'CURRENT.json',dict(status='MONITORING_CHAIN',utc=core.utc(),attempt=attempt,owner=core.identity(os.getpid()),child=core.identity(child.pid)))
                time.sleep(20)
            if child.returncode==0:return
        core.atomic(directory/'CURRENT.json',dict(status='NEEDS_ATTENTION',utc=core.utc(),reason='Bounded controller retries exhausted'))


def priority_pending():
    """The named comparison evaluations get first use of their assigned host."""
    manifest=w.read(E/'validation/p_continue_20261107/MANIFEST.json')
    relevant=[]
    for job in manifest.get('jobs',[]):
        name=job['name']
        protected=(name.startswith('expandedplain_20261109_') and any(x in name for x in ('core','dev','hard'))
                   or name.startswith('idle1109_variant_expanded_plain_')
                   or name in ('idle1109_blank_expanded_plain_original','idle1109_blank_expanded_plain_empty'))
        if not protected or job.get('assigned_host','a100-2')!=KEY:continue
        d=E/'validation/p_continue_20261107/jobs'/job['name']
        terminal=w.read(d/'TERMINAL.json')
        if terminal.get('status') in ('COMPLETE','FAILED'):continue
        if job.get('summary'):
            summary=w.read(Path(job['summary']))
        elif job.get('descriptor'):
            descriptor=w.read(Path(job['descriptor']));summary=w.read(Path(descriptor['out'])/'summary.json')
        else:
            summary={}
        if not summary.get('valid_complete',summary.get('complete',False)):relevant.append(job['name'])
    return relevant


def dispatch_once():
    place=w.read(H/'PLACEMENT.json')
    if all(place.get('jobs',{}).get(name,{}).get('cluster')=='h20' for name in placement.JOBS):
        return dict(phase='EXCLUSIVE_H20_ASSIGNMENT',placement=place)
    if not placement.a100_allowed():return dict(phase='WAIT_ACKNOWLEDGED_A100_PLACEMENT')
    assigned=w.read(R/'BATCH_ASSIGNED.json')
    if assigned:return dict(phase='ALREADY_ASSIGNED',assignment=assigned)
    blocked=priority_pending()
    if blocked:return dict(phase='WAIT_PRIORITY_EVALUATIONS',pending=blocked)
    snap=snapshot()
    if snap['idle']!=list(range(8)):return dict(phase='WAIT_SINGLE_HOST_EIGHT_IDLE_GPUS',gpu=snap)
    R.mkdir(parents=True,exist_ok=True)
    with (R/'assignment.lock').open('a') as global_lock:
        try:fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(phase='WAIT_OTHER_ALLOCATOR')
        if w.read(R/'BATCH_ASSIGNED.json'):return dict(phase='ALREADY_ASSIGNED')
        if not placement.a100_allowed():return dict(phase='PLACEMENT_CHANGED')
        leases=acquire_all()
        if not leases:return dict(phase='GPU_BECAME_BUSY')
        job_handles=[]
        try:
            chosen=jobs()
            if len(chosen)!=2:raise ValueError('Expected two curveall jobs')
            for job in chosen:
                d=H/'runtime/jobs'/job['name'];d.mkdir(parents=True,exist_ok=True)
                handle=(d/'job.lock').open('a');job_handles.append(handle)
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if list((d/'jobs').glob('*/STARTED.json')) or (d/'ASSIGNED.json').exists():raise RuntimeError('Prior A100 attempt exists; preserve it')
            groups={chosen[0]['name']:list(range(4)),chosen[1]['name']:list(range(4,8))}
            binding=dict(status='ALLOCATED_NOW_STARTING',utc=core.utc(),host=HOST,host_key=KEY,jobs=groups,
                         all_eight_idle_rechecked_under_locks=True,cluster='a100',authorization=placement.AUTHORIZATION)
            core.atomic(R/'BATCH_ASSIGNED.json',binding)
            children=[]
            for i,job in enumerate(chosen):
                gpus=groups[job['name']]
                handles=[handle for g in gpus for handle in leases[g]]+[job_handles[i]]
                fds=tuple(handle.fileno() for handle in handles)
                command=['/usr/bin/python3','-B','-u',str(Path(__file__)),'--job-supervise',job['name'],'--gpus',','.join(map(str,gpus)),'--fds',','.join(map(str,fds))]
                logpath=R/(job['name']+'.supervisor.log')
                with logpath.open('a') as log:
                    child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds,start_new_session=True)
                children.append(dict(job=job['name'],owner=core.identity(child.pid),gpus=gpus,log=str(logpath)))
            binding.update(status='CHAINS_STARTED',children=children);core.atomic(R/'BATCH_ASSIGNED.json',binding)
            return dict(phase='CHAINS_STARTED',assignment=binding)
        finally:
            for handles in leases.values():
                for handle in handles:handle.close()
            for handle in job_handles:handle.close()


def run():
    if KEY not in ('a100-1','a100-2','a100-3'):raise RuntimeError('A100-only dispatcher')
    node=R/'nodes'/KEY;node.mkdir(parents=True,exist_ok=True)
    with (node/'controller.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            result=dispatch_once();core.atomic(node/'CURRENT.json',dict(result,utc=core.utc(),owner=core.identity(os.getpid()),host=HOST))
            if result['phase'] in ('CHAINS_STARTED','ALREADY_ASSIGNED','EXCLUSIVE_H20_ASSIGNMENT'):return
            if KEY=='a100-3':
                try:
                    fallback=placement.central_fallback()
                    core.atomic(R/'H20_FALLBACK_CURRENT.json',dict(fallback,utc=core.utc()))
                except Exception:
                    core.atomic(R/'H20_FALLBACK_CURRENT.json',dict(status='WAIT_SAFE_HANDSHAKE_RECOVERY',utc=core.utc(),error=traceback.format_exc()))
            time.sleep(30)


def start():
    node=R/'nodes'/KEY;node.mkdir(parents=True,exist_ok=True)
    old=w.read(node/'STARTED.json')
    if core.alive(old.get('owner',{})):print(json.dumps(dict(old,status='EXISTING')));return
    with (node/'controller.log').open('a') as log:
        process=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    value=dict(status='WAITING_CONTROLLER_STARTED',owner=core.identity(process.pid),utc=core.utc(),host=HOST)
    core.atomic(node/'STARTED.json',value);print(json.dumps(value))


def supervise():
    node=R/'nodes'/KEY;node.mkdir(parents=True,exist_ok=True)
    with (node/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            with (node/f'poller_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                core.atomic(node/'SUPERVISOR.json',dict(status='MONITORING_CPU_DISPATCHER',utc=core.utc(),
                    owner=core.identity(os.getpid()),child=core.identity(child.pid),attempt=attempt))
                time.sleep(20)
            if child.returncode==0:return
        core.atomic(node/'SUPERVISOR.json',dict(status='NEEDS_ATTENTION',utc=core.utc(),reason='Three CPU dispatcher recoveries exhausted'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--start',action='store_true');p.add_argument('--supervise',action='store_true')
    p.add_argument('--job-run',choices=placement.JOBS);p.add_argument('--job-supervise',choices=placement.JOBS)
    p.add_argument('--gpus');p.add_argument('--fds');a=p.parse_args()
    if a.job_run or a.job_supervise:
        function=job_run if a.job_run else job_supervise
        function(a.job_run or a.job_supervise,list(map(int,a.gpus.split(','))),list(map(int,a.fds.split(','))))
    elif a.run:run()
    elif a.start:start()
    elif a.supervise:supervise()
    else:print(json.dumps(dict(a100_allowed=placement.a100_allowed(),jobs=jobs(),checkpoint_root=str(E/'checkpoints'),poll_only=True)))
