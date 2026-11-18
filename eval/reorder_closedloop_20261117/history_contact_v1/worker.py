"""Sixteen resumable native sim slots for 50 tasks x20 official pi05 episodes."""
import argparse
import copy
import hashlib
import json
import os
import time
import traceback
import numpy as np
import sys
from pathlib import Path
from common50 import JOB, W, read, HERE,CHECKPOINT,MODE,PORT,atomic,sha,source_check,contract,selections,identity,episode_dir,existing
# Bind this job's common50 before exposing the historical helper directory.
sys.path.insert(0,str(Path(__file__).resolve().parents[2].parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'))
from official_adapter import noise
from physical_trace_official import PhysicalTrace
from official_audit import verify_episode
import run_native
from step_monitor import Monitor
from replan import should_replan, RULE
from semantics import Goals
run_native.HERE=HERE
load_runtime=run_native.load_runtime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['sentinel','all'],required=True)
    parser.add_argument('--shard',type=int,choices=range(16),required=True);parser.add_argument('--port',type=int,default=PORT)
    args=parser.parse_args();source_check();assert args.port == PORT+args.shard//2
    reg=json.loads((HERE/'official_registration.json').read_text())
    assert reg['checkpoint'] == str(CHECKPOINT)
    ev,video,official=load_runtime(f'OFFICIAL-{args.shard}')
    client=ev.WebsocketClientPolicy('127.0.0.1',args.port)
    meta=client.get_server_metadata()
    assert meta['mode']==MODE and meta['checkpoint']==str(CHECKPOINT) and meta['step']==JOB['step']
    assert (meta['state_dim'],meta['control_dim'],meta['cameras'],meta['horizon'],meta['execute_steps'],meta['denoise_steps'])==(14,14,3,50,50,10)
    assert meta['norm_stats_sha256']==reg['norm_stats_sha256']
    assert meta['registration_sha256']==sha(HERE/'official_registration.json')
    assert meta['source_receipt_sha256']==sha(HERE/'official_launcher_ready.json')
    assert not meta['custom_padding_constraint'] and not meta['smoothing']
    status=HERE/f'official_worker{args.shard}.json';completed=0
    try:
        for index,scene in enumerate(selections(args.stage)):
            # Independent one-task descriptor; all twenty original episode indices.
            old=existing(scene,reg)
            if old is not None:completed+=1;continue
            task,episode=scene['task'],scene['episode'];out=episode_dir(scene);out.mkdir(parents=True,exist_ok=True)
            # Preserve the error/partial artifacts from an interrupted prior attempt.
            prior=[p for p in out.iterdir() if p.name!='attempts']
            if prior:
                archive=out/'attempts'/f'{time.time_ns()}';archive.mkdir(parents=True)
                for path in prior:path.replace(archive/path.name)
            taskargs,_=official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name=MODE,ckpt_setting='30000'))
            taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
            atomic(status,dict(phase='setup',stage=args.stage,task=task,episode=episode,completed=completed,time=time.time()))
            env=official.class_decorator(task);recorder=None;trace=None;started=time.monotonic()
            commands=[];states=[];calls=[]
            try:
                env.setup_demo(now_ep_num=episode,seed=scene['seed'],is_test=True,**copy.deepcopy(taskargs))
                goals=Goals(env,task)
                def changed_goal():
                    changed,_=goals.sample()
                    return goals.changed_seen if task=='click_bell' else changed
                env.check_success=changed_goal
                env.set_instruction(instruction=scene['language']);obs=env.get_obs();trace=PhysicalTrace(env)
                expert=read(W/'experts'/task/f'episode{episode:03d}'/'STEPS.json')
                monitor=Monitor(env,expert['initial'],expert['log'],expert['steps'])
                device=env.scene.render_system.device;assert device.cuda_id==0
                renderer=dict(cuda_id=device.cuda_id,pci_string=device.pci_string,name=device.name,visible_gpu=os.environ['CUDA_VISIBLE_DEVICES'])
                recorder=video.Recorder(out,obs['observation']['head_camera']['rgb'],10)
                env.eval_video_path=str(out);env._set_eval_video_ffmpeg(recorder.process)
                while not official.is_episode_end(env):
                    images=[np.asarray(obs['observation'][k]['rgb']) for k in ('head_camera','left_camera','right_camera')]
                    state=np.asarray(obs['joint_action']['vector']).copy();sample_noise=noise(scene['seed'],episode,len(calls))
                    if not calls:
                        with (out/'first_inputs.npz').open('wb') as stream:
                            np.savez_compressed(stream,**{f'image_{i}':x for i,x in enumerate(images)},
                                policy_state=state,actual_qpos=trace.actual()[0],noise=sample_noise)
                    instruction=scene['language'] if JOB['condition']=='taskcmd' else monitor.caption()
                    env.set_instruction(instruction=instruction)
                    infer_start=time.monotonic()
                    answer=client.predict_action(dict(image=images,state=state,lang=instruction,noise=sample_noise))
                    if not answer.get('ok'):raise RuntimeError(str(answer))
                    data=answer['data'];actions=np.asarray(data['actions'])
                    assert actions.shape==(50,14) and actions.dtype.kind=='f' and np.isfinite(actions).all()
                    noise_sha=hashlib.sha256(sample_noise.tobytes()).hexdigest();assert data['noise_sha256']==noise_sha
                    calls.append(dict(command_index=len(commands),instruction=instruction,step_index=monitor.k,noise_sha256=noise_sha,
                        image_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in images],
                        state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),action_dtype=str(actions.dtype),
                        inference_wall_s=time.monotonic()-infer_start,adapter_wall_s=data['adapter_wall_s'],
                        policy_timing=data['official_policy_timing']))
                    for action in actions:
                        if official.is_episode_end(env):break
                        before=np.asarray(obs['joint_action']['vector']).copy()
                        trace.execute(action,before);commands.append(action.copy());states.append(before)
                        old_k=monitor.k
                        monitor.advance(env,len(commands))
                        goals.sample()
                        goals.sample_first_grasp(expert['steps'],len(commands))
                        if monitor.k>old_k:goals.record_grasp(old_k,expert['steps'][old_k]['frames'],len(commands))
                        obs=env.get_obs()
                        if should_replan(JOB['condition'],old_k,monitor.k):
                            calls[-1]['discarded_tail']=50-(len(commands)-calls[-1]['command_index'])
                            calls[-1]['replan_at_command']=len(commands)
                            break
                    atomic(status,dict(phase='evaluating',stage=args.stage,task=task,episode=episode,
                        commands=len(commands),calls=len(calls),physics_steps=trace.physics_tick,completed=completed,
                        time=time.time(),renderer=renderer))
                movie=recorder.finish(out/'evaluation.mp4');recorder=None
                physical=trace.save(out)
                atomic(out/'step_state_trace.json',dict(trace=monitor.trace,expert_steps=expert['steps'],expert_log=expert['log'],events=monitor.events,protocol=RULE if JOB['condition']!='taskcmd' else 'execute50_taskcmd'))
                with (out/'trajectory.npz').open('wb') as stream:np.savez_compressed(stream,commands=np.asarray(commands),states=np.asarray(states))
                assert physical['complete'] and physical['command_count']==len(commands)
                success=bool(env.eval_success)
                video_audit,telemetry_audit=verify_episode(out,scene,commands,states,success)
                artifacts=['evaluation.mp4','trajectory.npz','physical_trajectory.npz','physical_trajectory.json','first_inputs.npz']
                sem=goals.report();sem['expected_grasp_events']=sum(f['verb']=='grasp' for step in expert['steps'] for f in step['frames'])
                row=dict(identity(scene,reg),**monitor.report(),semantic=sem,complete=True,success=success,steps=len(commands),calls=calls,
                    policy_call_count=len(calls),execution_schedule=RULE if JOB['condition']!='taskcmd' else 'fixed50',max_execute_steps=50,elapsed_s=time.monotonic()-started,official_step_limit=int(env.step_lim),video=movie,
                    video_audit=video_audit,telemetry_audit=telemetry_audit,physical_trajectory=physical,
                    renderer=renderer,server_metadata=meta,artifact_sha256={name:sha(out/name) for name in artifacts},
                    official_take_action_recording=True,extra_simulation_steps=0,extra_observations=0,extra_renders=0)
                atomic(out/'result.json',row);atomic(out/'complete.json',row);completed+=1
            except BaseException:
                if trace is not None:trace.save(out)
                atomic(out/'execution_error.json',dict(error=traceback.format_exc(),elapsed_s=time.monotonic()-started))
                raise
            finally:
                if recorder is not None:recorder.finish()
                official.safe_close_env(env,clear_cache=True)
        atomic(status,dict(phase='complete',stage=args.stage,completed=completed,time=time.time()))
    finally:client.close()


if __name__=='__main__':main()
