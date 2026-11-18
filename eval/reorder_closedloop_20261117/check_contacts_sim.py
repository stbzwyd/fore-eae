"""Actual SAPIEN types and saved expert contact validation; not model evaluation."""
from reorder_common import *
import sys,copy
import numpy as np
sys.path.insert(0,str(E/'eval'));import eae_run
sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
from semantics import Goals,gripper_entities,entity_of,SEMANTICS_VERSION
_,_,official=load_runtime('contact-fix-check')
rows=[]
for task in ['blocks_ranking_rgb','click_bell']:
 source=W/'experts'/task/'episode000' if task=='blocks_ranking_rgb' else PRIOR/'experts'/task/'episode000'
 expert=read(source/'STEPS.json');actions=np.load(source/'actions.npy')
 scene=read(W/'PLAN.json')['scenes'][task][0]
 args,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='contact_fix_check',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
 env=official.class_decorator(task);env.setup_demo(now_ep_num=0,seed=scene['seed'],is_test=True,**copy.deepcopy(args))
 native_success=env.check_success;env.check_success=lambda:False
 try:
  goals=Goals(env,task)
  if task=='click_bell':goals.requested_arm=goals.default_arm
  types={a:dict(active_links=[dict(component=type(g[0].child_link).__name__,entity=type(entity_of(g[0].child_link)).__name__,name=entity_of(g[0].child_link).get_name()) for g in getattr(env.robot,a+'_gripper')],fixed_names=getattr(env.robot,a+'_fix_gripper_name'),all_names=[x.get_name() for x in gripper_entities(env,a)]) for a in ['left','right']}
  original_success=False;correct_contact=False;positive_frames=0
  for i,action in enumerate(actions):
   env.take_action(np.asarray(action).copy(),action_type='qpos')
   goals.sample();goals.sample_first_grasp(expert['steps'],i+1)
   if task=='click_bell':
    original_success|=bool(native_success());correct_contact|=goals.changed_seen
    positive_frames+=int(goals.sample()[0])
  row=dict(task=task,types=types,first_grasp=goals.first_grasp,native_bell_success=original_success,new_bell_success=correct_contact,positive_contact_frames=positive_frames,actions=len(actions),version=SEMANTICS_VERSION)
  assert (goals.first_grasp is not None and goals.first_grasp['compliant']) if task=='blocks_ranking_rgb' else (original_success and correct_contact),row
  rows.append(row);atomic(W/'CONTACT_SIM_CHECK.partial.json',dict(utc=now(),rows=rows))
 finally:official.safe_close_env(env,clear_cache=True)
atomic(W/'CONTACT_SIM_CHECK.json',dict(utc=now(),status='PASS',rows=rows))
print('PASS actual SAPIEN contacts and fixed-gripper entities')
