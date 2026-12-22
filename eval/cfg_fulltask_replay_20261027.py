#!/usr/bin/env python3
"""Record two original CFG task action sequences; never call a policy or alter evaluation rows."""
import argparse, copy, datetime, fcntl, hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
E=Path(__file__).resolve().parents[1]
HERE=E/'validation/cfg_fulltask_videos_20261027'
SOURCE=E/'eval/results/explore_e5_cfg_h203_pushs42_e1/beat_block_hammer'
OFFICIAL=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def worker(gpu):
 import numpy as np
 sys.path.insert(0,str(OFFICIAL))
 from physical_trace_official import PhysicalTrace
 from run_native import load_runtime
 ev,video,official=load_runtime('CFG-ORIGINAL-ACTION-REPLAY-20261027')
 chosen={}
 for p in sorted(SOURCE.glob('episode*/result.json')):
  row=json.loads(p.read_text());label='success' if row['success'] else 'failure'
  if label not in chosen:chosen[label]=(p,row)
 if set(chosen)!={'success','failure'}:raise RuntimeError('Need one original success and one original failure')
 rows=[]
 for label,(source,row) in chosen.items():
  out=HERE/('beat_block_hammer_'+label+'_'+source.parent.name)
  if out.exists():raise FileExistsError(f'Refuse to overwrite {out}')
  out.mkdir(parents=True);env=None;recorder=None;started=time.monotonic()
  atomic(HERE/'heartbeat.json',dict(status='replaying',utc=now(),gpu=gpu,label=label,source=str(source),output=str(out)))
  commands=np.load(source.parent/'trajectory.npz',allow_pickle=False)['commands']
  if commands.ndim!=2 or commands.shape[1]!=14 or commands.dtype.kind!='f' or not np.isfinite(commands).all():raise ValueError('Invalid original command array')
  try:
   taskargs,_=official.load_task_args(dict(task_name=row['task'],task_config='demo_clean',policy_name='EAE',ckpt_setting='eae'))
   taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
   env=official.class_decorator(row['task']);env.setup_demo(now_ep_num=row['episode'],seed=row['seed'],is_test=True,**copy.deepcopy(taskargs));env.set_instruction(instruction=row['language'])
   obs=env.get_obs();trace=PhysicalTrace(env)
   recorder=video.Recorder(out,obs['observation']['head_camera']['rgb'],10);env.eval_video_path=str(out);env._set_eval_video_ffmpeg(recorder.process)
   executed=0
   for i,action in enumerate(commands):
    if official.is_episode_end(env):break
    before=np.asarray(obs['joint_action']['vector']).copy();trace.execute(action,before);executed+=1;obs=env.get_obs()
    if i%50==0:atomic(HERE/'heartbeat.json',dict(status='replaying',utc=now(),gpu=gpu,label=label,source=str(source),executed=executed,total=len(commands)))
   movie=recorder.finish(out/'evaluation.mp4');recorder=None
   physical=trace.save(out)
   source_physics=np.load(source.parent/'physical_trajectory.npz',allow_pickle=False)
   replay_physics=np.load(out/'physical_trajectory.npz',allow_pickle=False)
   final_qpos_diff=float(np.max(np.abs(source_physics['physics_qpos'][-1]-replay_physics['physics_qpos'][-1])))
   same_success=bool(env.eval_success)==bool(row['success']);same_count=executed==len(commands)
   ffprobe=Path(sys.executable).with_name('ffprobe')
   if not ffprobe.exists():ffprobe=Path('/usr/bin/ffprobe')
   probe=subprocess.run([str(ffprobe),'-v','error','-show_entries','format=duration,size:stream=codec_name,width,height,nb_frames,r_frame_rate','-of','json',str(out/'evaluation.mp4')],capture_output=True,text=True,check=True,timeout=30)
   probe=json.loads(probe.stdout)
   if float(probe['format']['duration'])<=0 or not probe.get('streams'):raise RuntimeError('Unplayable video')
   result=dict(kind='original_recorded_action_replay_video',label=label,source_result=str(source),source_result_sha256=sha(source),source_trajectory_sha256=sha(source.parent/'trajectory.npz'),source_success=bool(row['success']),replay_success=bool(env.eval_success),success_matches=same_success,command_count_matches=same_count,original_commands=len(commands),replayed_commands=executed,original_command_dtype=str(commands.dtype),final_actual_arm_qpos_max_abs_diff=final_qpos_diff,source_scene={k:row[k] for k in ['task','episode','seed','language']},checkpoint=str(E/'checkpoints/pi05_aloha_full_base/motion_data_v2_push_s42/5000'),cfg_scale=1.5,execute_steps=25,replicate=0,policy_calls_in_replay=0,original_statistics_modified=False,video=movie,ffprobe=probe,physical=physical,utc=now(),elapsed_s=time.monotonic()-started)
   atomic(out/'replay_result.json',result);rows.append(result)
  finally:
   if recorder:recorder.finish()
   if env is not None:official.safe_close_env(env,clear_cache=True)
 status='PASS' if all(r['success_matches'] and r['command_count_matches'] for r in rows) else 'COMPLETE_UNMATCHED'
 atomic(HERE/'REPLAY_READY.json',dict(status=status,utc=now(),gpu=gpu,rows=rows))
 atomic(HERE/'heartbeat.json',dict(status=status,utc=now(),gpu=gpu,complete=2))
 return 0 if status=='PASS' else 2
def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--gpu',type=int);a=p.parse_args()
 if a.worker:return worker(a.gpu)
 HERE.mkdir(exist_ok=True,parents=True)
 master=(HERE/'controller.lock').open('a');fcntl.flock(master,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (HERE/'REPLAY_READY.json').exists():raise RuntimeError('Replay already finished; refuse duplicate run')
 import h20_launch,eae_launch
 for gpu in (4,5,7):
  lock=(E/'validation/recovery_20261026'/f'gpu{gpu}.lock').open('a')
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:lock.close();continue
  info=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
  rows=[x.split(',') for x in info.stdout.splitlines()];selected=next(x for x in rows if int(x[0])==gpu);uuid=selected[1].strip()
  apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
  if int(selected[2])>32 or any(uuid in x for x in apps.stdout.splitlines()):lock.close();continue
  env=eae_launch.sim_environment(eae_launch.clean_environment(),gpu)
  command=[str(eae_launch.SIM),str(Path(__file__).resolve()),'--worker','--gpu',str(gpu)]
  with (HERE/'replay.log').open('a') as log:
   child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
   atomic(HERE/'launcher.json',dict(status='running',utc=now(),pid=os.getpid(),worker_pid=child.pid,gpu=gpu,command=command,common_gpu_lock=str(Path(lock.name))))
   rc=child.wait()
  atomic(HERE/'launcher.json',dict(status='complete' if rc==0 else 'failed',utc=now(),pid=os.getpid(),worker_pid=child.pid,gpu=gpu,exitcode=rc))
  return rc
 raise RuntimeError('No publicly locked idle GPU among 4,5,7; preserve all running jobs')
if __name__=='__main__':
 try:raise SystemExit(main())
 except Exception:
  HERE.mkdir(exist_ok=True,parents=True);atomic(HERE/'ERROR.json',dict(utc=now(),error=traceback.format_exc()));raise
