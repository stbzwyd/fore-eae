"""Render saved hard-scene commands; no policy calls or evaluation changes."""
import argparse, copy, datetime, fcntl, hashlib, json, os
from pathlib import Path
import subprocess, sys, time

E=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SOURCE=E/'validation/hard3_20261105/a100_runtime/results'

def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def worker(model,gpu,episode=0):
    import numpy as np
    sys.path.insert(0,str(E/'eval/hard8_20261104'))
    from runtime import install_runtime,OFFICIAL
    install_runtime(HERE/(model+'_runtime'))
    sys.path.insert(0,str(OFFICIAL))
    from run_native import load_runtime
    from physical_trace_official import PhysicalTrace
    _,video,official=load_runtime('HARD-RANKING-SAVED-ACTIONS-VIDEO')
    src=SOURCE/('hard3_20261105_blocks_ranking_size_'+model+'_e1r0_a100')/'blocks_ranking_size'/f'episode{episode:03d}'
    row=json.loads((src/'result.json').read_text())
    out=HERE/(f'scene{episode:03d}_'+model+('_success' if row['success'] else '_failure'))
    out.mkdir(exist_ok=False)
    commands=np.load(src/'trajectory.npz',allow_pickle=False)['commands']
    taskargs,_=official.load_task_args(dict(task_name=row['task'],task_config='demo_randomized',policy_name='EAE',ckpt_setting='eae'))
    taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
    env=official.class_decorator(row['task']);recorder=None
    try:
        env.setup_demo(now_ep_num=row['episode'],seed=row['seed'],is_test=True,**copy.deepcopy(taskargs))
        env.set_instruction(instruction=row['language']);obs=env.get_obs();trace=PhysicalTrace(env)
        recorder=video.Recorder(out,obs['observation']['head_camera']['rgb'],10)
        env.eval_video_path=str(out);env._set_eval_video_ffmpeg(recorder.process)
        count=0
        for action in commands:
            if official.is_episode_end(env):break
            trace.execute(action,np.asarray(obs['joint_action']['vector']).copy());count+=1;obs=env.get_obs()
            if count%50==0:save(HERE/(model+'_progress.json'),dict(commands=count,total=len(commands),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        recorder.finish(out/'evaluation.mp4');recorder=None
        trace.save(out)
        original=np.load(src/'physical_trajectory.npz',allow_pickle=False)['physics_qpos']
        replayed=np.load(out/'physical_trajectory.npz',allow_pickle=False)['physics_qpos']
        sys.path.insert(0,str(E/'eval'))
        from ranking_diagnostics_20261106 import describe
        result=dict(source=str(src),seed=row['seed'],original_success=row['success'],replay_success=bool(env.eval_success),ranking_diagnostics=describe(env),
            success_matches=bool(env.eval_success)==bool(row['success']),original_commands=len(commands),replayed_commands=count,
            final_arm_qpos_max_abs_diff=float(np.abs(original[-1]-replayed[-1]).max()),policy_calls=0,
            source_commands_sha256=hashlib.sha256((src/'trajectory.npz').read_bytes()).hexdigest(),video=str(out/'evaluation.mp4'))
        save(out/'replay_result.json',result);print(json.dumps(result),flush=True)
    finally:
        if recorder:recorder.finish()
        official.safe_close_env(env,clear_cache=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=['b0','bottleneck42']);p.add_argument('--gpu',type=int);p.add_argument('--episode',type=int,default=0);a=p.parse_args()
    if a.worker:return worker(a.worker,a.gpu,a.episode)
    sys.path[:0]=[str(E/'eval'),str(E/'eval/gpu_pool_20261104')]
    import admission,eae_launch
    assert admission.allow_new_work()
    handles=[];children=[]
    for model,gpu in [('b0',6),('bottleneck42',7)]:
        for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/os.uname().nodename,E/'validation/recovery_20261026']:
            root.mkdir(parents=True,exist_ok=True);f=(root/('gpu'+str(gpu)+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
        used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        apps=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        assert used<=256 and not apps,(gpu,used,apps)
        env=eae_launch.sim_environment(eae_launch.clean_environment(),gpu);env['OMP_NUM_THREADS']='2'
        log=(HERE/(model+'.log')).open('ab')
        c=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(Path(__file__).resolve()),'--worker',model,'--gpu',str(gpu)],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(h.fileno() for h in handles))
        children.append(c);print('STARTED',model,gpu,c.pid,flush=True)
    codes=[c.wait() for c in children];save(HERE/'EXIT.json',dict(returncodes=codes));return max(codes)

if __name__=='__main__':raise SystemExit(main())
