"""Continuous native-scene full task; expert primitives or current-state oracle policy.
Only initial setup resets. Policy path has no expert replay or time-indexed labels.
"""
from pathlib import Path
import argparse,copy,datetime,hashlib,json,logging,sys,time,traceback
import numpy as np
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(HERE));sys.path.insert(0,str(E/'eval'))
from controller import Controller,CONFIG,ACTORS
from goal_r3 import install as install_goal
import eae_run

def atomic(path,value):eae_run.atomic(path,value)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def snapshot(env,task,tick,command):
 actor=getattr(env,ACTORS[task]);links={};actual={};qpos={}
 if task=='beat_block_hammer':target=env.block.get_pose().p
 elif task=='move_can_pot':target=env.target_pose.p
 elif task in ('move_pillbottle_pad','move_stapler_pad'):target=env.pad.get_pose().p
 else:target=actor.get_contact_point(0)[:3]
 for arm in ('left','right'):
  entity=getattr(env.robot,arm+'_entity');joints=list(entity.get_active_joints());values=np.asarray(entity.get_qpos());joint,mult,bias=getattr(env.robot,arm+'_gripper')[0];raw=float(values[joints.index(joint)]);scale=getattr(env.robot,arm+'_gripper_scale');actual[arm]=float(((raw-bias)/mult-scale[0])/(scale[1]-scale[0]));qpos[arm]=values.tolist();links[arm]={g[0].child_link.get_name() for g in getattr(env.robot,arm+'_gripper')}
 if links['left']&links['right']:raise RuntimeError('Ambiguous arm link names')
 contacts={a:False for a in links};button_contact={a:False for a in links};names=[]
 prefix={'click_alarmclock':'046_alarm-clock','click_bell':'050_bell'}.get(task)
 for contact in env.scene.get_contacts():
  if not len(contact.points):continue
  x,y=[c.entity.name for c in contact.bodies]
  matched=lambda n:n==actor.get_name() or (prefix is not None and prefix in n)
  if not matched(x) and not matched(y):continue
  other=y if matched(x) else x;names.append(other)
  for arm in links:
   if other not in links[arm]:continue
   contacts[arm]=True
   if prefix:
    xy=.03 if task=='click_alarmclock' else .025
    for point in contact.points:
     pos=np.asarray(point.position);button_contact[arm]|=bool(np.all(np.abs(pos[:2]-np.asarray(target)[:2])<xy) and abs(pos[2]-target[2])<.03)
 goal=bool(env.check_success()); native_goal=bool(getattr(env,'_variant_native_goal_seen',goal))
 return dict(tick=tick,command=command,actor=np.asarray(actor.get_pose().p).tolist(),target=np.asarray(target).tolist(),button=np.asarray(target).tolist(),button_contact=button_contact,actual_openness=actual,contact=contacts,contact_link_names=names,actual_qpos=qpos,ee={a:np.asarray(env.get_arm_pose(a))[:3].tolist() for a in links},goal=goal,native_original_goal=native_goal)

class SceneTap:
 def __init__(self,original,monitor):self.original,self.monitor=original,monitor
 def __getattr__(self,n):return getattr(self.original,n)
 def step(self,*args,**kwargs):
  answer=self.original.step(*args,**kwargs);self.monitor.tick+=1;self.monitor.capture();return answer
class Monitor:
 def __init__(self,env,task,arm):
  self.env,self.task,self.tick,self.command=env,task,0,-1;initial=snapshot(env,task,0,-1);self.controller=Controller(task,arm,initial['actor'],initial['actual_openness']);self.trace=[];self.original=env.scene;self.capture();env.scene=SceneTap(env.scene,self)
 def capture(self):
  s=snapshot(self.env,self.task,self.tick,self.command);self.controller.update(s)
  if self.tick%25==0:self.trace.append(s)
  return s
 def close(self):self.env.scene=self.original

def save_observation(env,directory,name,obs=None):
    obs=env.get_obs() if obs is None else obs
    np.savez_compressed(Path(directory)/('observation_'+name+'.npz'),state=np.asarray(obs['joint_action']['vector']),**{cam:np.asarray(obs['observation'][cam]['rgb']) for cam in eae_run.CAMERAS})


class NoGraspCandidate(RuntimeError):pass

def expert(env,task,arm,monitor,directory):
 original_choose=env.choose_grasp_pose
 def choose(*args,**kwargs):
  pair=original_choose(*args,**kwargs)
  if any(p is None for p in pair):raise NoGraspCandidate('Native choose_grasp_pose returned no feasible candidates')
  return pair
 env.choose_grasp_pose=choose
 from envs.utils import ArmTag,Action
 tag=ArmTag(arm);actor=getattr(env,ACTORS[task])
 if task=='beat_block_hammer':
  moves=[lambda:env.grasp_actor(env.hammer,arm_tag=tag,pre_grasp_dis=.12,grasp_dis=.01),lambda:env.move_by_displacement(tag,z=.07,move_axis='arm'),lambda:env.place_actor(env.hammer,target_pose=env.block.get_functional_point(1,'pose'),arm_tag=tag,functional_point_id=0,pre_dis=.06,dis=0,is_open=False)]
 elif task=='move_pillbottle_pad':
  moves=[lambda:env.grasp_actor(actor,arm_tag=tag,pre_grasp_dis=.06,gripper_pos=0),lambda:env.move_by_displacement(arm_tag=tag,z=.05),lambda:env.place_actor(actor,arm_tag=tag,target_pose=env.pad.get_functional_point(1),pre_dis=.05,dis=0,functional_point_id=0,pre_dis_axis='fp')]
 elif task=='move_can_pot':
  moves=[lambda:env.grasp_actor(actor,arm_tag=tag,pre_grasp_dis=.05),lambda:env.move_by_displacement(tag,y=-.1,z=.1),lambda:env.place_actor(actor,target_pose=env.target_pose,arm_tag=tag,pre_dis=.05,dis=0)]
 elif task=='move_stapler_pad':
  moves=[lambda:env.grasp_actor(actor,arm_tag=tag,pre_grasp_dis=.1),lambda:env.move_by_displacement(tag,z=.1,move_axis='arm'),lambda:env.place_actor(actor,target_pose=env.pad_pose,arm_tag=tag,pre_dis=.1,dis=0,constrain='align')]
 elif task=='click_alarmclock':
  moves=[lambda:(tag,[Action(tag,'move',env.get_grasp_pose(actor,pre_dis=.1,contact_point_id=0,arm_tag=tag)[:3]+[.5,-.5,.5,.5]),Action(tag,'close',target_gripper_pos=0.)]),lambda:env.move_by_displacement(tag,z=-.065),lambda:env.move_by_displacement(tag,z=.065)]
 else:
  moves=[lambda:env.grasp_actor(actor,arm_tag=tag,pre_grasp_dis=.1,grasp_dis=.1,contact_point_id=0),lambda:env.move_by_displacement(tag,z=-.045),lambda:env.move_by_displacement(tag,z=.045)]
 steps=[]
 for i,move in enumerate(moves):
  monitor.command=i
  try:action=move()
  except NoGraspCandidate as exc:
   env.plan_success=False;steps.append(dict(primitive_index=i,plan_success=False,planner_reason=str(exc),state=monitor.capture()));break
  env.move(action);monitor.capture();save_observation(env,directory,'expert_primitive'+str(i));steps.append(dict(primitive_index=i,plan_success=bool(env.plan_success),state=monitor.capture()))
  if not env.plan_success:break
 return {'primitive_steps':steps,'plan_success':bool(env.plan_success),'commands':[],'calls':[]}

def policy(env,case,client,official,monitor,directory):
 commands=[];calls=[];obs=env.get_obs();c=monitor.controller;recorded=set()
 while not official.is_episode_end(env):
  phase=c.phase()
  if phase=='done':break
  prompt=c.prompt()
  if phase not in recorded:save_observation(env,directory,'policy_'+phase,obs);recorded.add(phase)
  z=eae_run.noise(case['seed'],case['episode'],len(calls),0)
  answer=client.predict_action(dict(image=[np.asarray(obs['observation'][k]['rgb']) for k in eae_run.CAMERAS],state=np.asarray(obs['joint_action']['vector']),lang=prompt,noise=z))
  if not answer.get('ok'):raise RuntimeError(str(answer))
  data=answer['data'];actions=np.asarray(data['actions']);assert actions.shape==(50,14) and np.isfinite(actions).all();assert data['noise_sha256']==hashlib.sha256(z.tobytes()).hexdigest()
  calls.append(dict(command_index=len(commands),phase=phase,prompt=prompt,noise_sha256=data['noise_sha256'],predicate_before=monitor.capture()))
  for action in actions[:25]:
   if official.is_episode_end(env):break
   monitor.command=len(commands);env.take_action(np.asarray(action).copy(),action_type='qpos');commands.append(np.asarray(action).copy());obs=env.get_obs();monitor.capture()
   if c.phase()!=phase:break
 return {'commands':commands,'calls':calls,'plan_success':None}

def resume_existing(rp,manifest_hash):
    rp=Path(rp);r=json.loads(rp.read_text());assert r['manifest_sha256']==manifest_hash
    attempts=rp.parent/'technical_attempts';previous=len(list(attempts.glob('attempt*')))
    if r['complete'] or previous+1>=3:return r
    archive=attempts/('attempt%03d'%previous);archive.mkdir(parents=True,exist_ok=False)
    for old in list(rp.parent.iterdir()):
        if old.is_file():old.rename(archive/old.name)
    return None


def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--phase',choices=('expert','policy'),required=True);p.add_argument('--model',default='expert');p.add_argument('--port',type=int);p.add_argument('--limit',type=int);a=p.parse_args();manifest=json.loads(a.manifest.read_text());mh=hashlib.sha256(a.manifest.read_bytes()).hexdigest();out=E/'validation/variant_expand_20261031_r3'/a.model;out.mkdir(parents=True,exist_ok=True);logs=out/'logs';logs.mkdir(exist_ok=True)
 original=logging.FileHandler
 class ScopedHandler(original):
  def __init__(self,filename,*args,**kwargs):super().__init__(logs/Path(filename).name,*args,**kwargs)
 logging.FileHandler=ScopedHandler
 sys.path.insert(0,str(eae_run.OFFICIAL));from run_native import load_runtime
 ev,video,official=load_runtime('variant20261029_'+a.model)
 if a.phase=='expert':
  import cf_expert;cf_expert.cache_planners()
 client=ev.WebsocketClientPolicy('127.0.0.1',a.port) if a.phase=='policy' else None
 if client:
  meta=client.get_server_metadata();model=manifest['models'][a.model];assert meta['checkpoint']==model['checkpoint'] and meta['variant']=='check' and meta['horizon']==50 and meta['denoise_steps']==10
 completed={}
 try:
  for case in [c for c in manifest['cases'][:a.limit or None] for _ in range(3)]:
   target=out/case['task']/('episode%03d'%case['episode'])/case['variant'];rp=target/'result.json'
   if rp.exists():
    r=resume_existing(rp,mh)
    if r is not None:
     completed[(case['task'],case['episode'],case['variant'])]=r;continue
   target.mkdir(parents=True,exist_ok=True);env=None;monitor=None;started=time.monotonic();atomic(out/'heartbeat.json',dict(phase='SETUP',case=case,completed=len(completed),utc=now(),pid=__import__('os').getpid()))
   try:
    args,_=official.load_task_args(dict(task_name=case['task'],task_config='demo_clean',policy_name='variant20261029',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False,need_plan=a.phase=='expert')
    env=official.class_decorator(case['task']);env.setup_demo(now_ep_num=case['episode'],seed=case['seed'],is_test=True,**copy.deepcopy(args))
    default='left' if (env.block.get_functional_point(0,'pose').p[0] if case['task']=='beat_block_hammer' else getattr(env,ACTORS[case['task']]).get_pose().p[0])<0 else 'right';assert default==case['default_arm'],('scene default arm mismatch',default,case)
    install_goal(env,case['task'])
    monitor=Monitor(env,case['task'],case['requested_arm']);env.set_instruction(instruction=monitor.controller.prompt());data=expert(env,case['task'],case['requested_arm'],monitor,target) if a.phase=='expert' else policy(env,case,client,official,monitor,target)
    final=monitor.capture();goal=bool(env.eval_success or env.check_success());verdict=monitor.controller.verdict(goal);r=dict(case,model=a.model,phase=a.phase,machine=manifest['machine'],batch_id=manifest['batch_id'],manifest_sha256=mh,complete=True,utc=now(),elapsed_s=time.monotonic()-started,step_limit=int(env.step_lim),policy_commands=int(env.take_action_cnt),physics_ticks=monitor.tick,controller_config=CONFIG,verdict=verdict,native_original_goal_success=bool(getattr(env,'_variant_native_goal_seen',goal)),goal_definition=manifest['goal_definition'],plan_success=data['plan_success'],outcome=('plan_failed' if data['plan_success'] is False else 'success' if verdict['constrained_success'] is True else 'attribution_unknown' if verdict['constrained_success'] is None else 'execution_failed'),calls=data['calls'],final_state=final)
    np.savez_compressed(target/'commands.npz',commands=np.asarray(data['commands']));atomic(target/'physical_observations.json',dict(samples=monitor.trace,events=monitor.controller.events));r['artifact_sha256']={f:hashlib.sha256((target/f).read_bytes()).hexdigest() for f in ['commands.npz','physical_observations.json']+[p.name for p in target.glob('observation_*.npz')]}
    if a.phase=='expert':r['primitive_steps']=data['primitive_steps'];r['expert_budget_note']='Native finite three-primitive expert chain; feasibility evidence, not an equal-compute policy performance baseline.'
   except Exception:
    r=dict(case,model=a.model,phase=a.phase,manifest_sha256=mh,complete=False,outcome='technical_error',error=traceback.format_exc(),utc=now());atomic(target/'execution_error.json',r)
   finally:
    if monitor:monitor.close()
    if env:official.safe_close_env(env,clear_cache=True)
   atomic(rp,r);completed[(case['task'],case['episode'],case['variant'])]=r;atomic(out/'heartbeat.json',dict(phase='EVALUATING',completed=len(completed),last_case=case,utc=now(),pid=__import__('os').getpid()))
  schedule_finished=len(completed)==len(manifest['cases']);counts={k:sum(r['outcome']==k for r in completed.values()) for k in ['success','execution_failed','plan_failed','technical_error','attribution_unknown']};valid_complete=schedule_finished and counts['technical_error']==0;status='COMPLETE' if valid_complete and counts['attribution_unknown']==0 else 'COMPLETE_WITH_UNKNOWNS' if valid_complete else 'COMPLETE_WITH_ERRORS' if schedule_finished else 'PARTIAL';atomic(out/'summary.json',dict(status=status,schedule_finished=schedule_finished,valid_complete=valid_complete,measurement_complete=valid_complete and counts['attribution_unknown']==0,complete=valid_complete,cases=len(completed),expected=len(manifest['cases']),outcomes=counts,manifest_sha256=mh,utc=now(),phase=a.phase,model=a.model,all_fixed_cases_retained=True));atomic(out/'heartbeat.json',dict(phase=status if schedule_finished else 'SMOKE_COMPLETE',completed=len(completed),utc=now(),pid=__import__('os').getpid()))
 finally:
  if client:client.close()
if __name__=='__main__':main()
