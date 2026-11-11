"""Finite A100 expansion evaluation, using existing workers and durable runner."""
import argparse, concurrent.futures, datetime, fcntl, importlib.util, json, os
from pathlib import Path
import queue, signal, socket, subprocess, sys, time
HERE=Path(__file__).resolve().parent; E=HERE.parents[1]
TRAIN=E/'training/scaleup_20261104'; RUNTIME=HERE/'runtime'; SCENES=HERE/'fresh_scenes'
sys.path[:0]=[str(TRAIN),str(E/'eval')]
import queue_data as data
import eae_launch
import coverage_drain_20261109 as coverage_drain
sys.path.insert(0,str(E/'eval/coverage_20261109'))
import dispatch_policy_20261110 as closure_priority
q=data.q
q.RUNTIME=RUNTIME
READY=TRAIN/'runtime/EVAL_READY.json'; PY='/usr/bin/python3'
TERMINAL={'COMPLETE','COMPLETE_WITH_ERRORS','FAILED'}
read=data.read

def allow_new_scene(job=None):
    # User requested the existing full-task protocol for exact B0 reuse.
    # Retain this fresh-scene campaign; do not run both full50 chains at once.
    if read(E/'validation/scaleup50_reuse_20261110/USER_SCOPE.json').get('fresh50_dispatch_paused'):
        return False
    low = dict(job or {}, group='SCALEUP50')
    low.setdefault('name','scaleup50_scene_generation')
    return (coverage_drain.allow_new('scaleup50','a100-3',job)
            and closure_priority.allow_new(low,'a100-3'))

def state(phase,**kw): q.state(phase,**kw)
def progress(s): data.progress('扩大评测：'+s)
def put(path,obj): q.atomic(path,obj)
def command(script,*args,sim=False): return [str(eae_launch.SIM) if sim else PY,'-u','-B',str(HERE/script),*map(str,args)]

def attempt(job,gpu):
    """Adopt existing jobs; retry environment failures only, retaining attempts."""
    for i in range(4):
        d=RUNTIME/'jobs'/job['name']/f'attempt{i}';d.mkdir(parents=True,exist_ok=True)
        terminal=d/'TERMINAL.json';receipt=read(d/'STARTED.json');locks=[]
        if terminal.exists(): result=read(terminal)
        else:
            try:
                if receipt:
                    while q.alive(receipt['owner']): time.sleep(10)
                else:
                    if gpu is not None:
                        while not locks:
                            if not allow_new_scene(job):
                                put(d/'WAIT_ADMISSION.json',dict(reason='HIGHER_PRIORITY_OR_TRAIN_DRAIN',policy=str(closure_priority.OVERLAY),utc=q.utc()))
                                time.sleep(20);continue
                            locks=data.acquire_nightly([gpu]) or []
                            if locks and not allow_new_scene(job):
                                for handle in locks:handle.close()
                                locks=[]
                            if not locks:
                                put(d/'WAIT_ADMISSION.json',data.admission.decision())
                                time.sleep(20)
                    env=eae_launch.clean_environment()
                    if gpu is not None and job.get('sim'):env=eae_launch.sim_environment(env,gpu)
                    if gpu is None:env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORM_NAME='cpu')
                    env.update(OMP_NUM_THREADS='8',CRAFT_LOCK_FDS=','.join(str(f.fileno()) for f in locks),
                               SCALE_EVAL_LOCK_FDS=','.join(str(f.fileno()) for f in locks))
                    cmd=[str(x).replace('{gpu}',str(gpu)) for x in job['command']]
                    log=d/'command.log';runner=[PY,'-u','-B',str(TRAIN/'train_runner.py'),'--directory',str(d),'--',*cmd]
                    with log.open('a') as stream:
                        child=subprocess.Popen(runner,cwd=E,env=env,stdin=subprocess.DEVNULL,stdout=stream,
                            stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in locks),start_new_session=True)
                    receipt=dict(owner=q.identity(child.pid),command=cmd,log=str(log),gpu=gpu,utc=q.utc())
                    put(d/'STARTED.json',receipt)
                    while child.poll() is None:time.sleep(10)
                ex=read(d/'EXIT.json');text=Path(receipt['log']).read_text(errors='replace')
                rc=ex.get('returncode');ok=rc==0
                # EAE can finish its queue with missing scenes: keep that distinction.
                if ok and job.get('summary'):
                    summary=read(job['summary']);ok=bool(summary.get('complete',summary.get('valid_complete',False)))
                result=dict(status='COMPLETE' if ok else 'FAILED',exit_code=rc,
                    environment_failure=rc in (-9,-11,-15,137) or any(x in text.lower() for x in data.ENV_ERRORS),
                    log=receipt['log'],utc=q.utc())
                put(terminal,result)
            finally:
                for f in locks:f.close()
        if result['status']=='COMPLETE':return result
        if not result['environment_failure'] or i==3:
            progress(f"{job['name']}失败，保留结果并继续独立任务：{result['log']}");return result
    return result

def batch(label,jobs,gpu=True):
    pending=queue.Queue()
    for j in jobs:pending.put(j)
    def lane(index):
        rows=[]
        while True:
            try:j=pending.get_nowait()
            except queue.Empty:return rows
            rows.append(dict(name=j['name'],**attempt(j,index if gpu else None)))
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8 if gpu else 1) as pool:
        futures={pool.submit(lane,g):g for g in range(8 if gpu else 1)}
        while futures:
            done,_=concurrent.futures.wait(futures,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
            state('RUNNING',stage=label,queued=pending.qsize(),lanes=len(futures),
                  admission=data.admission.decision(),new_dispatch_paused=not allow_new_scene(),dispatch_policy=str(closure_priority.OVERLAY))
            for f in done: rows.extend(f.result());del futures[f]
    put(RUNTIME/(label+'.json'),dict(utc=q.utc(),results=rows))
    return all(r['status']=='COMPLETE' for r in rows)

def cpu(name,cmd):
    if not batch(name,[dict(name=name,command=cmd)],gpu=False):raise RuntimeError('Required preparation failed: '+name)

def model_jobs(path):
    jobs=[]
    for entry in read(path)['jobs']:
        spec=read(entry['job']);jobs.append(dict(name=entry['name'],command=command('launch_eval.py','--job',entry['job'],'--gpu','{gpu}'),summary=str(Path(spec['out'])/'summary.json')))
    return jobs

def reports():
    for rep in (0,1):
        cpu('report_e0_'+str(rep),command('analyze_e0.py','--jobs',HERE/'paired/JOBS.json','--models','expanded_fm,expanded_bottleneck','--replicate',rep,'--cf-root',HERE/'cf_feasibility','--calibration-root',HERE/'calibration_view','--output',HERE/f'reports/e0_r{rep}',sim=True))
    cpu('report_e1_variant',command('report_campaign.py',sim=True))

def run():
    if socket.gethostname()!='deepx-a100-40g-3':raise RuntimeError('A100-3 only')
    RUNTIME.mkdir(exist_ok=True);lock=(RUNTIME/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not READY.exists():
        current=read(TRAIN/'runtime/CURRENT.json')
        if current.get('phase') in ('FAILED','NEEDS_ATTENTION'):raise RuntimeError('Upstream training failed; weights unavailable')
        state('WAIT_MODELS',ready=str(READY));time.sleep(20)
    ready=read(READY);assert ready['status']=='EVAL_READY'
    for cp in ready['checkpoints'].values():assert (Path(cp)/'params/_METADATA').exists()
    data.claim_drain()
    put(RUNTIME/'TRAIN_HANDOFF_ACK.json',dict(status='ACCEPTED',owner='scaleup_20261104',utc=q.utc(),pid=os.getpid()))
    plan=read(HERE/'EVAL_PLAN.json')
    jobs=[dict(name='scene_'+t,sim=True,command=command('generate_eval_scenes.py','worker','--root',SCENES,'--task',t,sim=True)) for t in plan['tasks50']]
    batch('generate_scenes',jobs)
    cpu('freeze_scenes',command('generate_eval_scenes.py','freeze','--root',SCENES))
    cpu('support_candidates',command('report_e0_support.py','--scene-root',SCENES,'--cf-root',HERE/'cf_feasibility','--output',HERE/'reports/support_candidates',sim=True))
    batch('cf_feasibility',[dict(name='feasible_'+t,sim=True,command=command('cf_feasibility_worker.py','--scene-root',SCENES,'--output',HERE/'cf_feasibility','--task',t,sim=True)) for t in plan['cf_unseen_tasks8']+plan['cf_train_tasks16']])
    cpu('support_expert',command('report_e0_support.py','--scene-root',SCENES,'--cf-root',HERE/'cf_feasibility','--output',HERE/'reports/support_expert',sim=True))
    for label,models,selected in [('paired','MODEL_REGISTRY_SCALEUP.json','expanded_fm,expanded_bottleneck'),('calibration','MODEL_REGISTRY_CALIBRATION.json','b0_calibration')]:
        cpu('prepare_'+label,command('prepare_eval.py','jobs','--scene-root',SCENES,'--output',HERE/label,'--models',HERE/models,'--select',selected,'--label',label,'--machine','a100-3'))
    # Two single-scene technical runs first; unchanged worker/selection criteria.
    small=[]
    for entry in read(HERE/'paired/JOBS.json')['jobs']:
        spec=read(entry['job'])
        if spec['kind']=='e1' and spec['tasks']==[plan['tasks50'][0]]:
            spec.update(name=spec['name']+'_smoke',episodes=[0],out=spec['out']+'_smoke')
            p=HERE/'smoke_jobs'/(spec['name']+'.json');put(p,spec)
            small.append(dict(name=spec['name'],command=command('launch_eval.py','--job',p,'--gpu','{gpu}'),summary=str(Path(spec['out'])/'summary.json')))
    if not batch('technical_smoke',small):raise RuntimeError('Single-scene technical failure; inspect before full model evaluation')
    batch('paired',model_jobs(HERE/'paired/JOBS.json'))
    batch('calibration',model_jobs(HERE/'calibration/JOBS.json'))
    for entry in read(HERE/'calibration/JOBS.json')['jobs']:
        spec=read(entry['job']);t=spec['tasks'][0];dest=HERE/'calibration_view'/t;dest.parent.mkdir(exist_ok=True)
        if not dest.is_symlink():dest.symlink_to(Path(spec['out'])/t,target_is_directory=True)
    models=read(HERE/'MODEL_REGISTRY_SCALEUP.json');models['ctrl42']=read(HERE/'MODEL_REGISTRY.json')['ctrl42'];put(HERE/'VARIANT_MODELS.json',models)
    cpu('prepare_variant',command('variant_prepare.py','--scene-root',SCENES,'--models',HERE/'VARIANT_MODELS.json','--select',','.join(models),'--output',HERE/'VARIANT_MANIFEST.json','--machine','a100-3','--label','expanded'))
    full=read(HERE/'VARIANT_MANIFEST.json');jobs=[]
    for ti,t in enumerate(plan['variant_tasks6']):
        part=dict(full,cases=[c for c in full['cases'] if c['task']==t],cases_per_model=40)
        p=HERE/'variant_manifests'/(t+'.json');put(p,part)
        for mi,m in enumerate(['expert',*models]):
            root=HERE/'variants'/t
            jobs.append(dict(name='variant_'+t+'_'+m,command=command('run_variant_job.py','--manifest',p,'--output-root',root,'--phase','expert' if m=='expert' else 'policy','--model',m,'--gpu','{gpu}','--port',54000+ti*40+mi),summary=str(root/'validation/craft_variant_r4_20261101'/m/'summary.json')))
    batch('variants',jobs)
    reports()
    failed=[p for p in RUNTIME.glob('*.json') if isinstance(read(p).get('results'),list) and any(r['status']!='COMPLETE' for r in read(p)['results'])]
    state('COMPLETE_WITH_ERRORS' if failed else 'COMPLETE',failed_batches=[str(p) for p in failed])
    data.drain(False,enabled=False);progress('扩大评测链结束；报告已保存，失败和缺失场景均保留。')

def supervise():
    RUNTIME.mkdir(exist_ok=True);lock=(RUNTIME/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for i in range(4):
        if read(RUNTIME/'CURRENT.json').get('phase') in TERMINAL:return
        with (RUNTIME/f'controller_{i}_{time.time_ns()}.log').open('x') as log:
            p=subprocess.Popen([PY,'-u','-B',str(Path(__file__)),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        born=time.time();who=q.identity(p.pid)
        while p.poll() is None:
            put(RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',owner=q.identity(os.getpid()),child=who,attempt=i,utc=q.utc()))
            current=read(RUNTIME/'CURRENT.json');stamp=datetime.datetime.fromisoformat(current.get('utc',q.utc())).timestamp()
            if time.time()-max(stamp,born)>1200:
                if q.alive(who):os.kill(who['pid'],signal.SIGTERM)
                p.wait(timeout=30);break
            time.sleep(20)
        if p.returncode==0 or read(RUNTIME/'CURRENT.json').get('phase') in TERMINAL:return
    state('FAILED',error='Controller recovery limit reached; durable workers may still finish')
    data.drain(False,enabled=False);progress('控制器恢复达到上限；已释放本批调度限制，活动作业仍持GPU锁。')

if __name__=='__main__':
    sys.path.insert(0,str(E/'eval/queue_cleanup_20261111'))
    from retirement_policy import guard as retirement_guard
    retirement_guard('scaleup50_fresh')
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
    if a.supervise:supervise()
    elif a.run:
        try:run()
        except Exception as exc:
            state('FAILED',error=repr(exc));data.drain(False,enabled=False);progress('链路停止：'+repr(exc));raise
    else:print(json.dumps(dict(status='PREPARED',wait=str(READY),e1_per_model=1000,e0_tasks=24,variant_per_model=240)))
