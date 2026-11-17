"""Expert plan/replay plus native qpos chunk runner gate, frozen thresholds."""
from closed_common import *
import argparse,copy,pickle,sys,time,traceback
import numpy as np
sys.path.insert(0,str(E/'eval'));import eae_run,step_annotate,step_captions
sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
from step_monitor import Monitor
from replan import should_replan, RULE

def run(task,limit=10):
 _,_,official=load_runtime('stepcmd-expert-'+task)
 args,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'))
 args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
 for scene in panel()['scenes'][task][:limit]:
  ep=scene['episode'];out=W/'experts'/task/f'episode{ep:03d}';out.mkdir(parents=True,exist_ok=True)
  if (out/'GATE_REPLAN10.json').exists():continue
  def build(paths=None):
   env=official.class_decorator(task)
   if paths is None:env.setup_demo(now_ep_num=ep,seed=scene['seed'],is_test=True,**copy.deepcopy(args))
   else:
    with step_annotate.replay_planner():env.setup_demo(now_ep_num=ep,seed=scene['seed'],is_test=True,**dict(copy.deepcopy(args),need_plan=False,**paths))
    env.set_path_lst(dict(args,need_plan=False,**paths))
   return env
  try:
   saved=out/'expert.pkl'
   if saved.exists():initial,log,paths=pickle.loads(saved.read_bytes());qpos=np.load(out/'actions.npy')
   else:
    old=E/'validation/sibling_swap_probe_20261116/inputs'/task/f'episode{ep:03d}'/'expert.pkl'
    source=None
    if old.exists():paths,_,_=pickle.loads(old.read_bytes());source=str(old)
    else:
     for attempt in range(3):
      env=build()
      try:
       env.play_once();ok=bool(env.plan_success and env.check_success());paths=dict(left_joint_path=copy.deepcopy(env.left_joint_path),right_joint_path=copy.deepcopy(env.right_joint_path))
      finally:official.safe_close_env(env,clear_cache=True)
      if ok:break
     if not ok:raise RuntimeError('Expert planning failed three attempts')
    env=build(paths);frames=[];log=[]
    try:
     initial=step_annotate.actors(env);step_annotate.instrument(env,frames,log);env.play_once();ok=bool(env.plan_success and env.check_success())
    finally:official.safe_close_env(env,clear_cache=True)
    if not ok:raise RuntimeError('Expert stored-path replay failed')
    qpos=np.asarray(frames);np.save(out/'actions.npy',qpos)
    saved.write_bytes(pickle.dumps((initial,log,paths)))
    atomic(out/'SOURCE.json',dict(scene=scene,source=source,expert_sha256=sha(saved),action_count=len(qpos)))
   steps=step_captions.Episode(task,dict(actors=initial,steps=log)).steps()
   assert len(steps)==len(log) and steps
   atomic(out/'STEPS.json',dict(initial=initial,log=log,steps=steps))
   # Expert recorded drive targets go through the same native qpos API and
   # 50-command boundaries as policies. The completion judge never controls replay.
   env=build();commands=0
   try:
    monitor=Monitor(env,initial,log,steps)
    cursor=0;call_boundaries=[]
    while cursor<len(qpos) and not official.is_episode_end(env):
     call_boundaries.append(cursor)
     # Oracle replan supplies the remaining correct trajectory from the current state.
     chunk=qpos[cursor:cursor+50]
     for action in chunk:
      if official.is_episode_end(env):break
      old_k=monitor.k
      env.take_action(np.asarray(action).copy(),action_type='qpos');commands+=1;cursor+=1
      monitor.advance(env,commands)
      if should_replan('stepcmd',old_k,monitor.k):break
    success=bool(env.check_success());gate=success and monitor.k==len(steps)
    atomic(out/'GATE_REPLAN10.json',dict(scene=scene,pass_gate=gate,task_success=success,commands=commands,expert_action_count=len(qpos),**monitor.report(),utc=now(),protocol=RULE,call_boundaries=call_boundaries))
   finally:official.safe_close_env(env,clear_cache=True)
  except Exception:
   atomic(out/'GATE_REPLAN10.json',dict(scene=scene,pass_gate=False,technical_error=traceback.format_exc(),utc=now()))
  rows=[read(W/'experts'/task/f'episode{i:03d}'/'GATE_REPLAN10.json') for i in range(limit)]
  atomic(W/'experts'/task/'STATUS.json',dict(utc=now(),completed=sum(bool(x) for x in rows),passed=sum(x.get('pass_gate',False) for x in rows),expected=limit))
 rows=[read(W/'experts'/task/f'episode{i:03d}'/'GATE_REPLAN10.json') for i in range(limit)]
 atomic(W/'experts'/task/('VALIDATION_REPLAN10.json' if limit==50 else 'VALIDATION_REPLAN10.json'),dict(utc=now(),complete=all(rows),passed=sum(x.get('pass_gate',False) for x in rows),expected=limit,status='PASS' if sum(x.get('pass_gate',False) for x in rows)>=limit else 'FAIL',rows=rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--limit',type=int,default=10);a=p.parse_args();run(a.task,a.limit)
