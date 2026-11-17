"""Replay the exact historical scenes; save only 0/25/50% expert observations."""
import argparse,copy,json,pickle,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/interface_diagnosis_20261117'; OLD=E/'validation/sibling_swap_probe_20261116'
sys.path.insert(0,str(E/'eval'))
import eae_launch,eae_run,step_annotate
import numpy as np

def main(task):
 panel=json.loads((OLD/'PANEL.json').read_text());out=W/'inputs'/task;out.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
 _,_,official=load_runtime('sibling-expert-'+task)
 taskargs,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'));taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
 for scene in panel['scenes'][task]:
  ep=scene['episode'];root=out/f'episode{ep:03d}';root.mkdir(exist_ok=True)
  if (root/'READY.json').exists() or (root/'ERROR.json').exists():continue
  started=time.monotonic()
  def build(paths=None):
   env=official.class_decorator(task)
   if paths is None:env.setup_demo(now_ep_num=ep,seed=scene['seed'],is_test=True,**dict(copy.deepcopy(taskargs),need_plan=True))
   else:
    with step_annotate.replay_planner():env.setup_demo(now_ep_num=ep,seed=scene['seed'],is_test=True,**dict(copy.deepcopy(taskargs),need_plan=False,**paths))
    env.set_path_lst(dict(taskargs,need_plan=False,**paths))
   return env
  try:
   saved=OLD/'inputs'/task/f'episode{ep:03d}'/'expert.pkl'
   if not saved.exists(): raise RuntimeError('Missing frozen expert plan; no new planning in this diagnostic')
   if saved.exists():paths,n,plancheck=pickle.loads(saved.read_bytes())
   else:
    plancheck=[]
    for attempt in range(3):
     env=build();frames=[];steps=[]
     try:
      step_annotate.instrument(env,frames,steps);env.play_once();ok=bool(env.plan_success and env.check_success());paths=dict(left_joint_path=copy.deepcopy(env.left_joint_path),right_joint_path=copy.deepcopy(env.right_joint_path));n=len(frames);plancheck.append(dict(attempt=attempt,success=ok,frames=n))
     finally:official.safe_close_env(env,clear_cache=True)
     if ok:break
    if not ok or n<4:raise RuntimeError('No successful expert plan in three attempts')
    saved.write_bytes(pickle.dumps((paths,n,plancheck)))
   target=[0,int(.25*n),int(.5*n)];env=build(paths);frames=[];steps=[];shots={}; labels={}
   try:
    env.set_instruction(instruction=scene['language']);step_annotate.instrument(env,frames,steps);count=env._take_picture
    def capture(k):
     obs=env.get_obs(); actors=([env.block1,env.block2,env.block3] if hasattr(env,'block3') else [env.bottle1,env.bottle2]); ids=([0,1,2] if hasattr(env,'block3') else [int(getattr(env,'bottle1_id',13)),int(getattr(env,'bottle2_id',16))]); labels[k]=dict(xyz=[np.asarray(a.get_pose().p,dtype=float).tolist() for a in actors],identity=ids,identity_kind='rgb' if hasattr(env,'block3') else 'bottle_model_id');shots[k]=([np.asarray(obs['observation'][c]['rgb'],np.uint8).copy() for c in eae_run.CAMERAS],np.asarray(obs['joint_action']['vector'],np.float32).copy())
    capture(0)
    def picture():
     if env.FRAME_IDX in target and env.FRAME_IDX not in shots:capture(env.FRAME_IDX)
     count()
    env._take_picture=picture;env.play_once();success=bool(env.plan_success and env.check_success());actual=len(frames)
   finally:official.safe_close_env(env,clear_cache=True)
   assert success and actual==n and all(k in shots for k in target),(success,actual,n,list(shots))
   np.savez_compressed(root/'observations.npz',frames=np.asarray(target),state=np.stack([shots[k][1] for k in target]),**{c:np.stack([shots[k][0][i] for k in target]) for i,c in enumerate(['head','left','right'])})
   eae_run.atomic(root/'LABELS.json',dict(frames=target,labels=[labels[k] for k in target],identity_slots_constant=task!='pick_diverse_bottles',bottle_order_is_not_sequential=task.startswith('pick_')))
   oldobs=np.load(OLD/'inputs'/task/f'episode{ep:03d}'/'observations.npz'); same_state=bool(np.allclose(oldobs['state'],np.stack([shots[k][1] for k in target]),atol=1e-6,rtol=0)); same_images=all(np.array_equal(oldobs[c],np.stack([shots[k][0][i] for k in target])) for i,c in enumerate(['head','left','right'])); eae_run.atomic(root/'REPLAY_COMPARE.json',dict(state_match=same_state,images_match=same_images,labels_apply_to='new co-recorded observations.npz; same input shared by both models'))
   eae_run.atomic(root/'READY.json',dict(task=task,**scene,total_expert_frames=n,sampled_frames=target,expert_attempts=plancheck,replay_success=success,elapsed_s=time.monotonic()-started))
  except Exception:eae_run.atomic(root/'ERROR.json',dict(task=task,**scene,error=traceback.format_exc()))
  eae_run.atomic(out/'PROGRESS.json',dict(task=task,finished=ep+1,expected=30,ready=len(list(out.glob('episode*/READY.json'))),errors=len(list(out.glob('episode*/ERROR.json')))))
 eae_run.atomic(out/'COMPLETE.json',dict(complete=True,ready=len(list(out.glob('episode*/READY.json'))),errors=len(list(out.glob('episode*/ERROR.json')))))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args();main(a.task)
