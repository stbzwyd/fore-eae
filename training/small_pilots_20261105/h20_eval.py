"""Finite pilot-to-evaluation handoff. Checkpoints are already shared; no transfer."""
from pathlib import Path
import argparse,copy, datetime, fcntl, json, os, socket, subprocess, time, traceback,signal
import external_assignment as external
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK=SHARED/'training/small_pilots_20261105/runtime_h20'
LEGACY=Path('/home/yandong.wang/a100root')/str(ROOT).lstrip('/')
REG=LEGACY/'eval/craft_h20_20261101'
MODELS=('p','c','s','moda')
TERMINAL={'COMPLETE','FAILED','CANCELLED','SKIPPED_TRAINING_FAILED'}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
    try:return json.loads(Path(p).read_text())
    except FileNotFoundError:return {}
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def name(model,kind,rep):return f'sep2x2dev_20261105_{model}_{kind}_r{rep}'
def jobs_for(model,info,templates):
    index=MODELS.index(model);jobs=[]
    for order,(kind,rep) in enumerate([('e0',0),('e0',1),('e1',0)]):
        job=copy.deepcopy(templates[kind]);job.update(info);n=name(model,kind,rep)
        job.update(name=n,case='smallpilot_'+model,model_group='smallpilot_'+model,
            machine='h20-4',batch_id='h20_sep2x2_20261105',comparison_batch='bnsdev_20261104',reference_execution_batch='bnsdev_20261104',
            training_seed=42,replicate=rep,panel='dev_odd' if kind=='e0' else 'screen2',
            episodes=list(range(1,20,2)) if kind=='e0' else list(range(20,40)),
            out=str(SHARED/'eval/results'/n),physical_out=str(SHARED/'eval/results'/n),
            attempts_root=str(SHARED/'eval/craft_h20_20261101/runtime/attempts'),
            schedule_priority=[2 if kind=='e0' else 3,2100+order,index],port_base=65000+10*(index*3+order),
            wait_original_drop15=False,small_pilot=True,total_training_updates=5000,selection='first',
            matched_baseline='bnsdev_20261104_bns43_control42',reference_baseline='bnsdev_20261104_bns43_fm42',comparison_protocol='same machine, frozen scenes and noise; distinct execution batch explicitly labelled',test_locked=True)
        if model in MODELS:job['trained_check_head']=False
        jobs.append(job)
    return jobs
def register(arm,event):
    cp=Path(event['checkpoint'])
    for n in ['_CHECKPOINT_METADATA','params/_METADATA']:
        if not (cp/n).exists():raise FileNotFoundError(cp/n)
    files=[dict(path=str(p.relative_to(cp)),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(cp.rglob('*')) if p.is_file()]
    receipt=WORK/'eval'/f'{arm}_CHECKPOINT.json';atomic(receipt,dict(status='PASS',verified=True,checkpoint=str(cp),checkpoint_dir=str(cp),files=files,verification='Completed native checkpoint metadata and immutable file stat inventory; original training event retained',event=event,utc=now()))
    with (REG/'registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);registry=read(REG/'REGISTRY.json');templates=read(REG/'TEMPLATES.json')
        models={}
        models[arm]=dict(checkpoint=str(cp),checkpoint_layout='native',checkpoint_receipt=str(receipt),checkpoint_evidence=[],service=event['service'])
        alljobs=[j for m,info in models.items() for j in jobs_for(m,info,templates)]
        for job in alljobs:
            previous=[j for j in registry['jobs'] if j['name']==job['name']]
            if previous and previous!=[job]:raise RuntimeError('Existing pilot job differs '+job['name'])
            if not previous:registry['jobs'].append(job)
        if not (WORK/'eval/REGISTRY_BEFORE.json').exists():atomic(WORK/'eval/REGISTRY_BEFORE.json',read(REG/'REGISTRY.json'))
        atomic(REG/'REGISTRY.json',registry)
    atomic(WORK/'eval'/f'{arm}_REGISTERED.json',dict(status='REGISTERED',utc=now(),jobs=[j['name'] for j in alljobs]))
    state=read(REG/'runtime/state.json')
    if state.get('phase') in ('COMPLETE','COMPLETE_WITH_FAILURES'):
        state['phase']='WAIT_NEXT_CHECKPOINT';atomic(REG/'runtime/state.json',state)
    # Keeper's own exclusive lock makes this idempotent; existing native workers
    # and their identities are adopted by controller_r2, never killed.
    argv=['bash',str(SHARED/'validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh'),'h20-4',
        '/usr/bin/python3','-B',str(ROOT/'eval/craft_h20_20261101/controller_r2.py'),'--supervise']
    with (WORK/'eval/keeper_ensure.log').open('a') as out:
        subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
def once():
    external.sync_results(WORK, {arm:('moda_20261105_branchw_s42' if arm=='moda' else
        'sep2x2_20261105_'+{'p':'plain','c':'componly','s':'seponly'}[arm]+'_s42') for arm in MODELS})
    registry=read(REG/'REGISTRY.json');state=read(REG/'runtime/state.json').get('jobs',{})
    gate=[j['name'] for j in registry.get('jobs',[]) if j['name'].startswith('bnsdev_20261104_bns43_') and j['kind']=='e1']
    gate_open=bool(gate) and all(state.get(n,{}).get('status') in TERMINAL for n in gate)
    outcomes={};registered=[]
    for arm in MODELS:
        done=read(WORK/'arms'/arm/'TERMINAL.json');event=read(WORK/'eval_requests'/f'{arm}.json')
        if done.get('status')=='FAILED':outcomes[arm]='SKIPPED_TRAINING_FAILED';continue
        if not event:
            outcomes[arm]='WAIT_EXTERNAL_CHECKPOINT' if done.get('external') and done.get('status')=='COMPLETE' else 'WAIT_TRAINING'
            continue
        if not gate_open:outcomes[arm]='WAIT_S43_E1';continue
        if not (WORK/'eval'/f'{arm}_REGISTERED.json').exists():register(arm,event)
        registered.extend(read(WORK/'eval'/f'{arm}_REGISTERED.json')['jobs'])
        outcomes[arm]='REGISTERED'
    names=sorted(set(registered));current=read(REG/'runtime/state.json').get('jobs',{})
    terminal=all(v in ('REGISTERED','SKIPPED_TRAINING_FAILED') for v in outcomes.values()) and all(current.get(n,{}).get('status') in TERMINAL for n in names)
    result=dict(utc=now(),status='TERMINAL' if terminal else 'WAIT_OR_RUNNING',arms=outcomes,s43_e1_gate=gate_open,
        jobs={n:current.get(n,{}).get('status','PENDING') for n in names})
    atomic(WORK/'eval/CURRENT.json',result)
    if terminal:atomic(WORK/'eval/ALL_TERMINAL.json',dict(result,retained_failures=True))
    return terminal
def main():
    if not socket.gethostname().startswith('dsw-256313-'):raise RuntimeError('H20-4 only')
    os.umask(0);(WORK/'eval').mkdir(parents=True,exist_ok=True)
    with (WORK/'eval/watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(96*60):
            try:
                if once():return
            except Exception:atomic(WORK/'eval'/f'ERROR_{time.time_ns()}.json',dict(utc=now(),error=traceback.format_exc()))
            time.sleep(60)
        atomic(WORK/'eval/DEADLINE.json',dict(status='FINITE_96H_LIMIT',utc=now()))
def identity(pid):
    p=Path('/proc')/str(pid)
    try:
        parts=(p/'stat').read_text().rsplit(')',1)[1].split()
        if parts[0]=='Z':return None
        return dict(pid=pid,start_ticks=int(parts[19]))
    except OSError:return None
def supervise():
    os.umask(0);(WORK/'eval').mkdir(parents=True,exist_ok=True)
    with (WORK/'eval/supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        adopted=next((v for v in read(WORK/'H204_STARTED.json') if v.get('label')=='eval'),None)
        who={k:adopted[k] for k in ('pid','start_ticks')} if adopted else None
        for attempt in range(4):
            if (WORK/'eval/ALL_TERMINAL.json').exists():return
            child=None
            if not who or identity(who['pid'])!=who:
                with (WORK/'eval'/f'watch_{time.time_ns()}.log').open('x') as out:
                    child=subprocess.Popen(['/usr/bin/python3','-B',str(HERE/'h20_eval.py')],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                who=identity(child.pid)
            while who and identity(who['pid'])==who:
                if child is not None and child.poll() is not None:break
                heartbeat=read(WORK/'eval/CURRENT.json').get('utc')
                if heartbeat and time.time()-datetime.datetime.fromisoformat(heartbeat).timestamp()>1200:
                    os.kill(who['pid'],signal.SIGTERM);break
                atomic(WORK/'eval/SUPERVISOR.json',dict(status='RUNNING',utc=now(),owner=identity(os.getpid()),child=who,attempt=attempt))
                time.sleep(20)
            if (WORK/'eval/ALL_TERMINAL.json').exists():return
        atomic(WORK/'eval/NEEDS_ATTENTION.json',dict(status='FINITE_RESTART_LIMIT',utc=now()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--supervise',action='store_true');a=p.parse_args()
    supervise() if a.supervise else main()
