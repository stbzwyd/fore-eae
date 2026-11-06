"""Replay existing commands for missing terminal poses; no policy or new scores.

Suppress only render synchronization after scene setup. Keep native take_action,
controller, timestep and scene.step. Verify each saved command's actual joints,
physics step count and success against the source before using reconstructed XY.
"""
import argparse,json,pathlib,sys,os,time,subprocess,fcntl,datetime,hashlib,copy
E=pathlib.Path(__file__).resolve().parents[2];W=E/'validation/blocks_attribution_20261106';SCRIPTS=pathlib.Path(__file__).resolve().parent

def worker(gpu):
 import numpy as np
 official_path=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50';sys.path.insert(0,str(official_path));sys.path.insert(0,str(E/'eval'))
 from run_native import load_runtime
 from physical_trace_official import PhysicalTrace
 from ranking_diagnostics_20261106 import describe
 _,_,official=load_runtime('RANKING-TERMINAL-RECONSTRUCTION')
 pending=json.loads((W/'REPLAY_PENDING.json').read_text())['rows'];out=W/'reconstructed';out.mkdir(exist_ok=True,parents=True)
 source_map=json.loads((W/'SOURCE_MAP.json').read_text()) if (W/'SOURCE_MAP.json').exists() else {}
 class Counter:
  def __init__(self,scene):self.original=scene;self.steps=0
  def __getattr__(self,k):return getattr(self.original,k)
  def step(self,*a,**kw):self.steps+=1;return self.original.step(*a,**kw)
 for n,r in enumerate(pending):
  original_source=r['source'];src=pathlib.Path(source_map.get(original_source,original_source));key=hashlib.sha256(original_source.encode()).hexdigest()[:20];p=out/(key+'.json')
  if p.exists() or p.with_name(key+'_error.json').exists():continue
  env=None
  try:
   meta=json.loads(src.read_text());commands=np.load(src.with_name('trajectory.npz'),allow_pickle=False)['commands'];physics=np.load(src.with_name('physical_trajectory.npz'),allow_pickle=False);original_actual=physics['command_actual_after'];physical_meta=json.loads(src.with_name('physical_trajectory.json').read_text())
   config='demo_randomized' if r['environment']=='hard' else 'demo_clean'
   args,_=official.load_task_args(dict(task_name='blocks_ranking_size',task_config=config,policy_name='EAE',ckpt_setting='eae'));args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
   env=official.class_decorator('blocks_ranking_size');env.setup_demo(now_ep_num=meta['episode'],seed=meta['seed'],is_test=True,**copy.deepcopy(args));env.set_instruction(instruction=meta['language']);reader=PhysicalTrace(env);counter=Counter(env.scene);env.scene=counter
   suppressed=not bool(getattr(env,'crazy_random_light',False))
   if suppressed:env._update_render=lambda:None
   xs=[];gs=[];maxdiff=0.;executed=0
   for action in commands:
    if official.is_episode_end(env):break
    env.take_action(action.copy(),action_type='qpos');actual,_=reader.actual();maxdiff=max(maxdiff,float(np.abs(actual-original_actual[executed]).max()));executed+=1
    xs.append([getattr(env,'block'+str(i)).get_pose().p.copy() for i in (1,2,3)]);gs.append([env.robot.get_left_gripper_val(),env.robot.get_right_gripper_val()])
   diag=describe(env);same_success=bool(env.eval_success)==bool(meta['success']);same_steps=counter.steps==physical_meta['physics_steps'];usable=same_success and same_steps and executed==len(commands) and maxdiff<=1e-5
   release=[]
   for i in range(1,len(gs)):
    if any(gs[i-1][j]<=.8<gs[i][j] for j in [0,1]):release.append(i+1)
   value=dict(source=original_source,local_evidence_path=str(src),original_success=meta['success'],replay_success=bool(env.eval_success),success_matches=same_success,command_count=executed,source_command_count=len(commands),physics_steps=counter.steps,source_physics_steps=physical_meta['physics_steps'],actual_arm_qpos_max_abs_diff_all_commands=maxdiff,usable=usable,ranking_diagnostics=diag,render_sync_suppressed=suppressed,policy_calls=0,last_release_proxy_command=max(release) if release else None,last_placement_command=None,last_placement_status='Native policy has no semantic place event; release commands recorded as auxiliary proxy only',utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   np.savez_compressed(out/(key+'.npz'),block_xyz=np.asarray(xs,np.float32),grippers=np.asarray(gs,np.float32));p.write_text(json.dumps(value,indent=2)+'\n')
  except Exception as ex:
   p.with_name(key+'_error.json').write_text(json.dumps(dict(source=str(src),error=repr(ex)))+'\n')
  finally:
   if env is not None:official.safe_close_env(env,clear_cache=True)
  (W/'RECONSTRUCTION_PROGRESS.json').write_text(json.dumps(dict(done=n+1,total=len(pending),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')

def run():
 assert os.uname().nodename=='deepx-a100-40g-2'
 with (W/'reconstruct_queue.lock').open('a') as owner:
  fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*60):
   if not (E/'validation/hard3_20261106_ranking_videos/EXTRA_COMPLETE.json').exists():time.sleep(60);continue
   root=E/'validation/gpu_pool_20261104/host_gpu_locks'/os.uname().nodename;root.mkdir(exist_ok=True,parents=True);h=(root/'gpu4.lock').open('a')
   try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:h.close();time.sleep(60);continue
   busy=subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip();used=int(subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))
   if busy or used>256:h.close();time.sleep(60);continue
   sys.path.insert(0,str(E/'eval'));import eae_launch
   env=eae_launch.sim_environment(eae_launch.clean_environment(),4);env['OMP_NUM_THREADS']='2'
   with (W/'reconstruct.log').open('ab') as log:c=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(pathlib.Path(__file__).resolve()),'--worker','--gpu','4'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=(h.fileno(),))
   code=c.wait();h.close();(W/'RECONSTRUCTION_EXIT.json').write_text(json.dumps(dict(returncode=code))+'\n')
   subprocess.run(['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B',str(SCRIPTS/'report.py')]);return
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--gpu',type=int);a=p.parse_args();worker(a.gpu) if a.worker else run()
