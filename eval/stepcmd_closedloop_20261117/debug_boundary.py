"""Read-only judge diagnostics on one cached expert replay; no policy evaluation."""
from closed_common import *
import sys,copy,pickle
import numpy as np
sys.path.insert(0,str(E/'eval'));import eae_run,step_annotate,step_eval
sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
from step_monitor import Monitor
_,_,official=load_runtime('stepcmd-boundary-debug')
task='pick_dual_bottles';scene=panel()['scenes'][task][0];root=W/'experts'/task/'episode000';d=read(root/'STEPS.json');actions=np.load(root/'actions.npy')
args,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
env=official.class_decorator(task);env.setup_demo(now_ep_num=0,seed=scene['seed'],is_test=True,**copy.deepcopy(args))
try:
 boundary=Monitor(env,d['initial'],d['log'],d['steps']);events=Monitor(env,d['initial'],d['log'],d['steps']);rows=[]
 for i,action in enumerate(actions):
  if official.is_episode_end(env):break
  env.take_action(action.copy(),action_type='qpos');n=i+1
  first=step_eval.step_success(env,d['log'][0],d['steps'][0]['frames'],boundary.before,boundary.objects,False)
  events.advance(env,n)
  if n%50==0 or official.is_episode_end(env):boundary.advance(env,n)
  state,poses=step_eval.snapshot(env,boundary.objects)
  rows.append(dict(command=n,first_step_pass=bool(first),event_k=events.k,boundary_k=boundary.k,state=state,poses=poses))
 atomic(W/'BOUNDARY_DEBUG.json',dict(utc=now(),task=task,scene=scene,task_success=bool(env.check_success()),boundary=boundary.report(),event_monitor=events.report(),first_step_pass_commands=[r['command'] for r in rows if r['first_step_pass']],rows=rows,diagnostic_only=True,model_protocol_unchanged=True))
finally:official.safe_close_env(env,clear_cache=True)
