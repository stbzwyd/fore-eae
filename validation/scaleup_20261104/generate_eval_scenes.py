"""New evaluation scene+E0 cache pipeline. One allocated GPU/task, never a policy."""
import argparse, copy, datetime, fcntl, hashlib, json, os, pickle, random, socket, subprocess, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(E/'eval'))
from prepare_eval import sha,write

def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def read(p,default=None):return json.loads(Path(p).read_text()) if Path(p).exists() else default
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
ACTORS={'click_alarmclock':'alarm','click_bell':'bell','move_can_pot':'can','move_pillbottle_pad':'pillbottle','move_stapler_pad':'stapler'}
JUDGED={('press','raise'),('raise','press'),('hover','grasp'),('grasp','push'),('release','close')}

def worker(a):
 import numpy as np
 import eae_run,step_annotate,step_captions
 sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
 from fore_robotwin_expert import checked_expert_rollout,ExpertSceneRejection
 from envs.utils.create_actor import UnStableError
 _,_,official=load_runtime('scaleup1104_'+a.task)
 plan=read(HERE/'EVAL_PLAN.json');entry=plan['candidates'][a.task];T=a.root/'runtime'/a.task;T.mkdir(parents=True,exist_ok=True)
 lock=(T/'task.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=read(T/'progress.json',dict(task=a.task,accepted=[],rejected=[],next_index=0,technical_failures=[]))
 args,_=official.load_task_args(dict(task_name=a.task,task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
 for i in range(state['next_index'],entry['candidate_count']):
  if len(state['accepted'])==entry['target_accepted']:break
  seed=entry['first_seed']+i;ep=len(state['accepted']);receipt=T/'receipts'/f'seed{seed}.json'
  # A receipt is durable before progress; resume never creates a different scene in that slot.
  row=read(receipt)
  if row is None:
   prior=[v for v in state['technical_failures'] if v['seed']==seed]
   if len(prior)>=3:raise RuntimeError('Three technical failures for same candidate: '+str(receipt))
   env=None;started=time.monotonic();atomic(T/'heartbeat.json',dict(utc=now(),task=a.task,seed=seed,accepted=ep,phase='EXPERT'))
   try:
    env=official.class_decorator(a.task);env.setup_demo(now_ep_num=ep,seed=seed,is_test=True,**copy.deepcopy(args))
    default=None
    if a.task in plan['variant_tasks6']:
     x=env.block.get_functional_point(0,'pose').p[0] if a.task=='beat_block_hammer' else getattr(env,ACTORS[a.task]).get_pose().p[0]
     default='left' if x<0 else 'right'
    initial=step_annotate.actors(env);frames=[];log=[];step_annotate.instrument(env,frames,log)
    info=checked_expert_rollout(env)
    if not(env.plan_success and env.check_success()):raise ExpertSceneRejection('Original expert failed')
    paths=dict(left_joint_path=copy.deepcopy(env.left_joint_path),right_joint_path=copy.deepcopy(env.right_joint_path))
    np.random.seed(seed);random.seed(seed);language=official.build_instruction(args,info,args['eval_instruction'],100)
    steps=step_captions.Episode(a.task,dict(actors=initial,steps=log)).steps();coverage={'steps':len(steps),'single_frame_steps':sum(len(s['frames'])==1 for s in steps),'counterfactual_kinds':{},'motion_pairs':{},'unjudged_motion_pairs':{}}
    for k,s in enumerate(steps):
     for cf in s['counterfactuals']:
      kind=cf['kind'];coverage['counterfactual_kinds'][kind]=coverage['counterfactual_kinds'].get(kind,0)+1
      if kind=='motion' and len(s['frames'])==1 and len(cf['frames'])==1:
       pair=(s['frames'][0]['verb'],cf['frames'][0]['verb']);key='->'.join(pair);label='motion_pairs' if pair in JUDGED else 'unjudged_motion_pairs';coverage[label][key]=coverage[label].get(key,0)+1
    cache=a.root/'expert'/a.task/f'episode{ep:03d}'/'expert.pkl';cache.parent.mkdir(parents=True,exist_ok=True);cache.write_bytes(pickle.dumps((initial,log,paths,time.monotonic()-started)))
    row=dict(status='ACCEPTED',task=a.task,episode=ep,seed=seed,language=language,default_arm=default,expert_cache=str(cache),expert_sha256=sha(cache),coverage=coverage,plan_success=True,goal_success=True,policy_used=False,utc=now(),plan_sha256=sha(HERE/'EVAL_PLAN.json'))
   except (UnStableError,ExpertSceneRejection) as exc:row=dict(status='EXPERT_REJECTED',task=a.task,seed=seed,reason=type(exc).__name__,message=str(exc),utc=now())
   except Exception:
    failure=dict(seed=seed,attempt=len(prior)+1,utc=now(),error=traceback.format_exc());atomic(T/'technical_failures'/f'seed{seed}_attempt{len(prior)+1}.json',failure);state['technical_failures'].append(failure);atomic(T/'progress.json',state);raise
   finally:
    if env is not None:official.safe_close_env(env,clear_cache=True)
   atomic(receipt,row)
  state['accepted' if row['status']=='ACCEPTED' else 'rejected'].append(row);state['next_index']=i+1;atomic(T/'progress.json',state)
 complete=len(state['accepted'])==entry['target_accepted'];atomic(T/'COMPLETE.json',dict(state,complete=complete,status='COMPLETE' if complete else 'CANDIDATES_EXHAUSTED'))
 if complete:write(a.root/'panels'/(a.task+'.json'),dict(task=a.task,complete=True,source='scaleup1104_fresh_expert_only',accepted=[dict(seed=r['seed'],language=r['language']) for r in state['accepted']]))
 return 0 if complete else 2

def freeze(a):
 plan=read(HERE/'EVAL_PLAN.json');panels={};entries=[];cases=[];missing=[];coverage={};allseeds=[]
 tasks=a.tasks.split(',') if getattr(a,'tasks',None) else plan['tasks50']
 assert len(tasks)==len(set(tasks)) and set(tasks)<=set(plan['tasks50'])
 for task in tasks:
  state=read(a.root/'runtime'/task/'COMPLETE.json')
  if not state or not state['complete']:missing.append(task);continue
  p=a.root/'panels'/(task+'.json');panels[task]=dict(path=str(p),sha256=sha(p));coverage[task]=[r['coverage'] for r in state['accepted']]
  for r in state['accepted']:
   assert r['plan_sha256']==sha(HERE/'EVAL_PLAN.json');cache=Path(r['expert_cache']);assert sha(cache)==r['expert_sha256'];allseeds.append(r['seed'])
   entries.append(dict(task=task,episode=r['episode'],seed=r['seed'],language=r['language'],target_relative_path=str(cache.relative_to(a.root/'expert')),target_sha256=r['expert_sha256']))
   if task in plan['variant_tasks6']:
    for variant in ['standard','swap']:
     cases.append(dict(task=task,episode=r['episode'],seed=r['seed'],source_language=r['language'],default_arm=r['default_arm'],requested_arm=r['default_arm'] if variant=='standard' else {'left':'right','right':'left'}[r['default_arm']],variant=variant))
 if missing:print(json.dumps({'status':'WAIT_EXPERT_TASKS','missing_tasks':missing}));return 2
 expected=sum(plan['candidates'][t]['target_accepted'] for t in tasks)
 expected_variants=sum(plan['candidates'][t]['target_accepted']*2 for t in tasks if t in plan['variant_tasks6'])
 assert len(entries)==expected and len(set(allseeds))==expected and len(cases)==expected_variants
 write(a.root/'expert/MANIFEST.json',dict(status='FROZEN_COMPLETE',schema_version=1,entries=entries,not_training_data=True,selection_rule='Same qualification rollout generated path and caption; no model outcomes'))
 write(a.root/'SUPPORT_COVERAGE.json',dict(status='CANDIDATE_CONDITION_COVERAGE_NOT_BEHAVIOR_VALIDATION',tasks=coverage,judged_motion_pairs=sorted('->'.join(x)for x in JUDGED),unsupported_conditions_excluded_not_failures=True))
 write(a.root/'VARIANT_CASES.json',dict(cases=cases,per_task_scenes=20,conditions=['standard','swap']))
 write(a.root/'MANIFEST.json',dict(status='FROZEN_COMPLETE',plan_sha256=sha(HERE/'EVAL_PLAN.json'),tasks=tasks,panels=panels,expert_manifest_sha256=sha(a.root/'expert/MANIFEST.json'),scenes=expected,policy_based_selection=False,seed_disjoint_from_train_reserved=True))
 print(json.dumps({'status':'FROZEN_COMPLETE','scenes':expected,'variant_cases':expected_variants}));return 0

def launch(a):
 import eae_launch
 lockpath=E/'validation/recovery_20261026'/f'gpu{a.gpu}.lock';lockpath.parent.mkdir(parents=True,exist_ok=True);lock=lockpath.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True);row=next(x.split(',')for x in rows.splitlines()if int(x.split(',')[0])==a.gpu);apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 if int(row[2])>256 or any(x.split(',')[0].strip()==row[1].strip()for x in apps.splitlines()):raise RuntimeError('GPU occupied; no process stopped')
 env=eae_launch.sim_environment(eae_launch.clean_environment(),a.gpu);env['OMP_NUM_THREADS']='8'
 command=[str(eae_launch.SIM),'-B','-u',str(Path(__file__)),'worker','--root',str(a.root),'--task',a.task]
 return subprocess.call(command,env=env,pass_fds=(lock.fileno(),))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['task','worker','freeze']);p.add_argument('--root',type=Path,required=True);p.add_argument('--task');p.add_argument('--tasks',help='Optional freeze-only task subset; default all 50');p.add_argument('--gpu',type=int);a=p.parse_args();a.root=a.root.resolve()
 if a.command=='task' and(a.gpu is None or not a.task):p.error('task requires --gpu and --task')
 if a.command=='worker' and not a.task:p.error('worker requires --task')
 sys.exit({'task':launch,'worker':worker,'freeze':freeze}[a.command](a))
