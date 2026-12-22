"""Finite resumable expert qualification and immutable100scene panels; no policy."""
import argparse, copy, datetime, fcntl, hashlib, json, os, pathlib, random
import socket, subprocess, sys, time, traceback

HERE=pathlib.Path(__file__).resolve().parent
E=HERE.parents[1]
sys.path.insert(0,str(E/'eval'))
import eae_launch
R=HERE/'runtime'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):return json.loads(pathlib.Path(p).read_text())if pathlib.Path(p).exists()else default
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def atomic(p,x):eae_launch.atomic(p,x)
def identity(pid):
    try:
        p=pathlib.Path('/proc')/str(pid);tail=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=int(tail[19]),uid=p.stat().st_uid,argv=(p/'cmdline').read_bytes().decode().split('\0')[:-1],state=tail[0])
    except (OSError,ValueError):return None
def alive(proof):
    x=identity(proof['pid'])if proof else None
    return bool(x and x['state']!='Z' and all(x.get(k)==proof.get(k)for k in ['pid','start_ticks','uid','argv']))
def dump_default(x):
    if hasattr(x,'tolist'):return x.tolist()
    if hasattr(x,'item'):return x.item()
    return repr(x)

def worker(task):
    import numpy as np
    plan=read(HERE/'PREPARATION.json');entry=plan['candidates'][task]
    sys.path.insert(0,str(eae_launch.FORE/'v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'))
    from run_native import load_runtime
    _,_,official=load_runtime('scene100pt_'+task)
    import fore_robotwin_expert
    from fore_robotwin_expert import checked_expert_rollout,ExpertSceneRejection
    from envs.utils.create_actor import UnStableError
    args,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'))
    args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
    T=R/task;T.mkdir(parents=True,exist_ok=True)
    state=read(T/'progress.json',dict(task=task,accepted=[],rejected=[],next_index=0,technical_failures=[]))
    runtime_sources={str(pathlib.Path(fore_robotwin_expert.__file__).resolve()):sha(fore_robotwin_expert.__file__),str(pathlib.Path(official.__file__).resolve()):sha(official.__file__)}
    atomic(T/'RUNTIME_SOURCE.json',dict(utc=now(),runtime_source_sha256=runtime_sources,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),machine=socket.gethostname(),pid=os.getpid(),protocol='original_checked_expert_acceptance'))
    for index in range(state['next_index'],len(entry['candidate_seeds'])):
        if len(state['accepted'])>=80:break
        seed=entry['candidate_seeds'][index];episode=20+len(state['accepted'])
        final=T/'receipts'/f'seed{seed}.json'
        if final.exists():
            row=read(final)
            if row['status']=='ACCEPTED':state['accepted'].append(dict(seed=seed,language=row['language'],episode=episode,receipt=str(final),receipt_sha256=sha(final)))
            else:state['rejected'].append(dict(seed=seed,receipt=str(final),receipt_sha256=sha(final)))
            state['next_index']=index+1;atomic(T/'progress.json',state);continue
        attempt=1+sum(r['seed']==seed for r in state['technical_failures'])
        atomic(T/'heartbeat.json',dict(utc=now(),phase='SETUP_AND_EXPERT',task=task,seed=seed,episode=episode,accepted=len(state['accepted']),rejected=len(state['rejected']),pid=os.getpid()))
        env=None;started=time.monotonic();row=None;technical=None
        try:
            env=official.class_decorator(task)
            env.setup_demo(now_ep_num=episode,seed=seed,is_test=True,**copy.deepcopy(args))
            info=checked_expert_rollout(env)
            if not(env.plan_success and env.check_success()):raise ExpertSceneRejection('expert unsuccessful')
            np.random.seed(seed);random.seed(seed)
            language=official.build_instruction(args,info,args['eval_instruction'],100)
            row=dict(status='ACCEPTED',task=task,seed=seed,episode=episode,language=language,plan_success=bool(env.plan_success),goal_success=bool(env.check_success()),scene_info=json.loads(json.dumps(info,default=dump_default)))
        except (UnStableError,ExpertSceneRejection)as exc:
            row=dict(status='EXPERT_REJECTED',task=task,seed=seed,episode=episode,reason=type(exc).__name__,message=str(exc))
        except Exception:
            technical=traceback.format_exc()
        finally:
            if env is not None:
                try:official.safe_close_env(env,clear_cache=True)
                except Exception:
                    technical=(technical or '')+'\nCleanup: '+traceback.format_exc()
        if technical:
            p=T/'technical_failures'/f'seed{seed}_attempt{attempt}.json'
            atomic(p,dict(status='TECHNICAL_FAILURE',utc=now(),task=task,seed=seed,episode=episode,attempt=attempt,error=technical,elapsed_s=time.monotonic()-started))
            state['technical_failures'].append(dict(seed=seed,attempt=attempt,path=str(p),sha256=sha(p)))
            atomic(T/'progress.json',state)
            raise RuntimeError(f'Technical failure retained at{p}; retry samecandidate in a fresh process')
        row.update(utc=now(),elapsed_s=time.monotonic()-started,source_plan_sha256=sha(HERE/'PREPARATION.json'),machine=socket.gethostname(),runtime_source_sha256=runtime_sources,policy_used=False)
        atomic(final,row)
        if row['status']=='ACCEPTED':state['accepted'].append(dict(seed=seed,language=row['language'],episode=episode,receipt=str(final),receipt_sha256=sha(final)))
        else:state['rejected'].append(dict(seed=seed,receipt=str(final),receipt_sha256=sha(final)))
        state['next_index']=index+1;atomic(T/'progress.json',state)
        atomic(T/'heartbeat.json',dict(utc=now(),phase='QUALIFIED'if row['status']=='ACCEPTED'else'REJECTED',task=task,seed=seed,accepted=len(state['accepted']),rejected=len(state['rejected']),pid=os.getpid()))
    complete=len(state['accepted'])==80
    atomic(T/'COMPLETE.json',dict(status='COMPLETE'if complete else'CANDIDATE_BUDGET_EXHAUSTED',complete=complete,utc=now(),task=task,accepted=state['accepted'],rejected=state['rejected'],technical_failures=state['technical_failures'],candidates_examined=state['next_index'],maximum_candidates=4000))
    return 0 if complete else 4

def freeze():
    prep=read(HERE/'PREPARATION.json');old=read(HERE/'ORIGINAL20.json');forbid=read(HERE/'FORBIDDEN_SEEDS.json')
    assert sha(HERE/'FORBIDDEN_SEEDS.json')==prep['forbidden_sha256']and sha(HERE/'ORIGINAL20.json')==prep['original20_sha256']
    forbidden=set(forbid['forbidden_seeds']);panels={};seeds=[]
    started=read(R/'FREEZE_STARTED.json')
    if started is None:started=dict(utc=now());atomic(R/'FREEZE_STARTED.json',started)
    for task in prep['tasks']:
        c=read(R/task/'COMPLETE.json');assert c and c['complete']and len(c['accepted'])==80
        scenes=[dict(s,split='original20',origin='original_official_expert_accepted_panel')for s in old['tasks'][task]]
        for i,s in enumerate(c['accepted']):
            p=pathlib.Path(s['receipt']);r=read(p);assert sha(p)==s['receipt_sha256']
            assert r['status']=='ACCEPTED' and r['plan_success'] and r['goal_success'] and not r['policy_used']
            assert r['source_plan_sha256']==sha(HERE/'PREPARATION.json')
            assert r['seed']==s['seed']and r['language']==s['language']and r['episode']==20+i
            assert s['seed']>=200000 and s['seed'] not in forbidden
            seeds.append(s['seed']);scenes.append(dict(s,split='screen2' if i<20 else 'main_rest',origin='private_seed_checked_expert_accepted'))
        assert [s['episode']for s in scenes]==list(range(100))
        panel=dict(complete=True,task=task,protocol='clean',accepted=[dict(seed=s['seed'],language=s['language'])for s in scenes],scenes=scenes,original20_reused=True,source='same_original_expert_acceptance_private_seed100pt')
        p=HERE/'panels'/f'{task}.json';p.parent.mkdir(parents=True,exist_ok=True)
        data=(json.dumps(panel,ensure_ascii=False,indent=2)+'\n').encode()
        if p.exists():assert p.read_bytes()==data
        else:
            with p.open('xb')as f:f.write(data)
        panels[task]=dict(path=str(p),sha256=sha(p),scenes=scenes,expert_completion=str(R/task/'COMPLETE.json'),expert_completion_sha256=sha(R/task/'COMPLETE.json'))
    assert len(seeds)==640 and len(set(seeds))==640 and not(set(seeds)&forbidden)
    manifest=dict(status='FROZEN_COMPLETE',protocol='robotwin_dev8_100pt_private_extension_20261029_v1',frozen_utc=started['utc'],machine='a100-3',batch='scene100pt_20261030_a1003',tasks=prep['tasks'],panels=panels,total_scenes=800,original20_scenes=160,new_expert_accepted_scenes=640,split_episodes=dict(original20=list(range(20)),screen2=list(range(20,40)),main_rest=list(range(40,100))),new_min_seed=min(seeds),train_eval_overlap_count=0,source_preparation=dict(path=str(HERE/'PREPARATION.json'),sha256=sha(HERE/'PREPARATION.json')),exclusion_audit=dict(path=str(HERE/'FORBIDDEN_SEEDS.json'),sha256=sha(HERE/'FORBIDDEN_SEEDS.json')),generator_source_sha256=sha(__file__),policy_based_scene_filtering=False,original20_policy_results_reuse='Only existing same-machine same-batch approvedoutputs; thismanifest carries no policyoutcomes',original_workers_modified=False)
    p=HERE/'MANIFEST.json';data=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open('xb')as f:f.write(data)
    (HERE/'MANIFEST.sha256').write_text(sha(p)+'  MANIFEST.json\n')
    pins={str(p):sha(p),str(HERE/'PREPARATION.json'):sha(HERE/'PREPARATION.json'),str(HERE/'FORBIDDEN_SEEDS.json'):sha(HERE/'FORBIDDEN_SEEDS.json')}
    pins.update({v['path']:v['sha256']for v in panels.values()})
    splits={label:dict(scene_panel=str(HERE/'panels'),episodes=list(episodes))for label,episodes in [('original',range(20)),('screen2',range(20,40)),('main_rest',range(40,100))]}
    atomic(HERE/'READY.json',dict(status='PASS',utc=now(),manifest=str(p),manifest_sha256=sha(p),scene_panel=str(HERE/'panels'),panels=splits,source_sha256=pins,total_scenes=800,new_expert_accepted_scenes=640,overlap_count=0))
    return manifest

def gpu_idle():
    r=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15);assert r.returncode==0
    rows=[s.strip().split(', ')for s in r.stdout.splitlines()];g=next(s for s in rows if int(s[0])==7)
    q=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15);assert q.returncode==0
    apps=[s for s in q.stdout.splitlines()if g[1]in s]
    return not apps and int(g[2])<1024,dict(gpu=g,compute_apps=apps,utc=now())

def run():
    R.mkdir(parents=True,exist_ok=True)
    with (R/'controller.lock').open('a')as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A former coordinator may have exited while its own inherited-lock
        # worker continues. Wait for that exact identity instead of duplicating.
        active=read(R/'ACTIVE_WORKER.json')
        while active and alive(active.get('identity')):
            atomic(R/'heartbeat.json',dict(utc=now(),phase='WAIT_OWN_PREVIOUS_WORKER',active=active));time.sleep(10)
        public=E/'validation/recovery_20261026/gpu7.lock';public.parent.mkdir(parents=True,exist_ok=True)
        with public.open('a')as lock:
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:atomic(R/'heartbeat.json',dict(utc=now(),phase='WAIT_GPU7_PUBLIC_LOCK'));time.sleep(15)
            idle,resource=gpu_idle();atomic(R/'RESOURCE_CHECK.json',resource)
            if not idle:raise RuntimeError('AllocatedGPU7has unexpected compute/memory; no process signalled')
            prep=read(HERE/'PREPARATION.json');failures=[]
            for task in prep['tasks']:
                if read(R/task/'COMPLETE.json',{}).get('complete'):continue
                attempts=read(R/task/'LAUNCH_ATTEMPTS.json',[])
                while len(attempts)<3:
                    env=eae_launch.sim_environment(eae_launch.clean_environment(),7)
                    cache=pathlib.Path('/tmp/eae_eval_cache')/'scene100pt_20261030'/task;cache.mkdir(parents=True,exist_ok=True)
                    env.update(OMP_NUM_THREADS='8',TMPDIR=str(cache),NUMBA_CACHE_DIR=str(cache),MPLCONFIGDIR=str(cache))
                    command=[str(eae_launch.SIM),'-B','-u',str(HERE/'generate.py'),'--worker',task]
                    folder=R/task;folder.mkdir(parents=True,exist_ok=True);log=folder/f'worker_attempt{len(attempts)}.log'
                    with log.open('xb')as out:child=subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=E/'eval',start_new_session=True,pass_fds=(lock.fileno(),))
                    a=dict(utc=now(),task=task,command=command,identity=identity(child.pid),log=str(log));attempts.append(a)
                    atomic(folder/'LAUNCH_ATTEMPTS.json',attempts);atomic(R/'ACTIVE_WORKER.json',a)
                    while child.poll()is None:
                        atomic(R/'heartbeat.json',dict(utc=now(),phase='EXPERT_QUALIFICATION',task=task,active=a,progress=read(folder/'heartbeat.json')));time.sleep(15)
                    atomic(folder/f'EXIT_attempt{len(attempts)-1}.json',dict(utc=now(),returncode=child.returncode,identity=a['identity']))
                    if child.returncode==0 and read(folder/'COMPLETE.json',{}).get('complete'):break
                    if child.returncode==4:break
                if not read(R/task/'COMPLETE.json',{}).get('complete'):failures.append(task)
            if failures:
                atomic(R/'TERMINAL.json',dict(status='FAILED_UNRESOLVED_EXPERT_GENERATION',utc=now(),failed_tasks=failures,final_manifest_published=False));return 4
            manifest=freeze();atomic(R/'TERMINAL.json',dict(status='COMPLETE',utc=now(),scenes=manifest['total_scenes'],manifest_sha256=sha(HERE/'MANIFEST.json')));return 0

def supervise():
    R.mkdir(parents=True,exist_ok=True)
    with (R/'keeper.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+48*3600;launches=0;child=None
        while time.monotonic()<deadline:
            if (R/'TERMINAL.json').exists():return 0 if read(R/'TERMINAL.json')['status']=='COMPLETE'else 4
            if child is None or child.poll()is not None:
                if launches>=3:atomic(R/'KEEPER_FAILED.json',dict(status='FAILED_RESTART_LIMIT',utc=now()));return 5
                log=R/f'controller_launch{launches}.log'
                with log.open('xb')as out:child=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'generate.py'),'--run'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                launches+=1
            atomic(R/'keeper.json',dict(utc=now(),pid=os.getpid(),controller=identity(child.pid),launches=launches,automatic_new_authentication=False));time.sleep(15)
        atomic(R/'KEEPER_FAILED.json',dict(status='FAILED_FINITE48H_DEADLINE',utc=now()));return 6

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');p.add_argument('--plan',action='store_true');args=p.parse_args()
    if args.worker:raise SystemExit(worker(args.worker))
    if args.run:raise SystemExit(run())
    if args.supervise:raise SystemExit(supervise())
    if args.plan:
        prep=read(HERE/'PREPARATION.json');print(json.dumps(dict(status='CPU_PLAN_READY',tasks=prep['tasks'],gpu=7,target=640,final_manifest_exists=(HERE/'MANIFEST.json').exists(),source_sha256=sha(__file__))));raise SystemExit(0)
    p.error('Choose--plan/--supervise/--run/--worker')
