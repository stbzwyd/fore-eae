"""Canonical actor labels, changed plan; scene geometry is never swapped."""
from reorder_common import *
import argparse,copy,pickle,sys,types,traceback
import numpy as np
sys.path.insert(0,str(E/'eval'));import eae_run,step_annotate,step_captions
sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
from semantics import Goals

def changed_play(env,task,goals):
 from envs.utils import ArmTag
 if task in ['stack_blocks_three','blocks_ranking_rgb']:
  env.last_gripper=None;env.last_actor=None
  for actor,slot in zip(['block3','block2','block1'],['block1','block2','block3']):
   if task=='stack_blocks_three':env.pick_and_place_block(getattr(env,actor))
   else:env.pick_and_place_block(getattr(env,actor),getattr(env,slot+'_target_pose'))
 elif task=='click_bell':
  arm=ArmTag(goals.requested_arm)
  env.move(env.grasp_actor(env.bell,arm_tag=arm,pre_grasp_dis=.1,grasp_dis=.1,contact_point_id=0))
  env.move(env.move_by_displacement(arm,z=-.045));goals.sample();env.move(env.move_by_displacement(arm,z=.045));goals.sample()
 else:
  original=type(env).play_once
  def flipped(value):return ArmTag(value).opposite
  variant=types.FunctionType(original.__code__,dict(original.__globals__,ArmTag=flipped),original.__name__,original.__defaults__,original.__closure__)
  variant(env)

def run(task):
 _,_,official=load_runtime('reorder-expert-'+task);plan=read(W/'PLAN.json')
 args,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='reorder',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
 for scene in plan['scenes'][task]:
  out=W/'experts'/task/f"episode{scene['episode']:03d}";out.mkdir(parents=True,exist_ok=True)
  if (out/'FEASIBILITY.json').exists():continue
  trials=[]
  try:
   for attempt in range(3):
    env=official.class_decorator(task);frames=[];log=[]
    try:
     env.setup_demo(now_ep_num=scene['episode'],seed=scene['seed'],is_test=True,**copy.deepcopy(args));goals=Goals(env,task)
     def success():
      changed,_=goals.sample();return goals.changed_seen if task=='click_bell' else changed
     env.check_success=success;initial=step_annotate.actors(env);step_annotate.instrument(env,frames,log)
     counted=env._take_picture
     def picture():counted();goals.sample()
     env._take_picture=picture;changed_play(env,task,goals);ok=bool(env.plan_success and success());trials.append(dict(attempt=attempt,plan_success=bool(env.plan_success),semantic_success=ok))
     paths=dict(left_joint_path=copy.deepcopy(env.left_joint_path),right_joint_path=copy.deepcopy(env.right_joint_path))
     steps=step_captions.Episode(task,dict(actors=initial,steps=log)).steps()
     if ok:
      atomic(out/'STEPS.json',dict(initial=initial,log=log,steps=steps,requested_arm=goals.requested_arm,requested_receiver=goals.requested_receiver))
      (out/'expert.pkl').write_bytes(pickle.dumps((initial,log,paths)));np.save(out/'actions.npy',np.asarray(frames))
    finally:official.safe_close_env(env,clear_cache=True)
    if ok:break
   atomic(out/'FEASIBILITY.json',dict(scene=scene,feasible=ok,trials=trials,utc=now(),label_space='physical red=block1 green=block2 blue=block3; no actor alias swapping'))
  except Exception as exc:
   detail=traceback.format_exc()
   if isinstance(exc,AssertionError) and str(exc)=='target_pose cannot be None for move action.' and 'grasp_actor' in detail:
    atomic(out/'FEASIBILITY.json',dict(scene=scene,feasible=False,planning_failure='no_candidate_grasp_pose',exception_trace=detail,utc=now()))
   else:atomic(out/'FEASIBILITY.json',dict(scene=scene,feasible=False,technical_error=detail,utc=now()))
  receipts=[read(W/'experts'/task/f"episode{s['episode']:03d}"/'FEASIBILITY.json') for s in plan['scenes'][task]]
  atomic(W/'experts'/task/'STATUS.json',dict(utc=now(),completed=sum(bool(x) for x in receipts),feasible=sum(x.get('feasible',False) for x in receipts),expected=50))
 rows=[read(W/'experts'/task/f"episode{s['episode']:03d}"/'FEASIBILITY.json') for s in plan['scenes'][task]]
 atomic(W/'experts'/task/'FEASIBILITY_COMPLETE.json',dict(utc=now(),complete=all(rows),episodes=[r['scene']['episode'] for r in rows if r.get('feasible')],rows=rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args()
 run(a.task)
 if a.task=='handover_block':
  receipt=read(W/'experts'/a.task/'FEASIBILITY_COMPLETE.json')
  if len(receipt['episodes'])<20:
   atomic(W/'experts'/a.task/'EXCLUDED.json',dict(utc=now(),feasible=len(receipt['episodes']),minimum=20,reason='Cross-arm feasibility below authorized minimum; geometry unchanged'));raise SystemExit(0)
  import subprocess
  subprocess.run([sys.executable,'-B','-u',str(H/'normal_expert.py')],check=True)
  assert read(W/'original_control/experts'/a.task/'VALIDATION_LATCH.json').get('status')=='PASS','Original handover expert gate failed'
