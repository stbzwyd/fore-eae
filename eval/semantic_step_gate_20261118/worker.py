"""Native policy and trajectories with semantic step transitions and frozen scene/noise."""
import copy
import hashlib
import os
import sys
import time
import traceback

import numpy as np
from suite import (HERE, E, OLD, REORDER, OUT, NATIVE, PANEL, atomic, now, read,
                   sha, scenes, directory)
from semantic_monitor import Monitor
from rgb_order import DIRECTIONAL, directional_steps
from semantics import Goals

sys.path.insert(0, str(NATIVE))
from official_adapter import noise
from official_audit import verify_episode
from physical_trace_official import PhysicalTrace
import run_native

def rollout(env, video, official, client, meta, config, scene, out):
    condition, model, task = config['condition'], config['model'], scene['task']
    episode = scene['episode']
    root = directory(condition, model, task)
    reordered = condition in ('reorder', DIRECTIONAL)
    expert_root = REORDER if reordered else OLD
    expert = read(expert_root/'experts'/task/f'episode{episode:03d}'/'STEPS.json')
    if condition == DIRECTIONAL:
        expert = dict(expert, steps=directional_steps(expert['steps']))
    monitor = Monitor(env, expert['initial'], expert['log'], expert['steps'])
    goals = Goals(env, task) if reordered else None
    official_success_seen = False
    if goals:
        native_success = env.check_success
        def changed_goal():
            nonlocal official_success_seen
            official_success_seen |= bool(native_success())
            return goals.sample()[0]
        # Preserve the previously registered reordered-task termination. Record the
        # native predicate separately even when the default sequence finishes first.
        env.check_success = changed_goal
    env.set_instruction(instruction=scene['language'])
    obs = env.get_obs()
    trace = PhysicalTrace(env)
    commands, states, calls = [], [], []
    recorder = video.Recorder(out, obs['observation']['head_camera']['rgb'], 10)
    env.eval_video_path = str(out)
    env._set_eval_video_ffmpeg(recorder.process)
    try:
        while not official.is_episode_end(env):
            images = [np.asarray(obs['observation'][camera]['rgb'])
                      for camera in ('head_camera','left_camera','right_camera')]
            state = np.asarray(obs['joint_action']['vector']).copy()
            eps_noise = noise(scene['seed'],episode,len(calls))
            if not calls:
                np.savez_compressed(out/'first_inputs.npz', **{f'image_{i}':v for i,v in enumerate(images)},
                                    policy_state=state, actual_qpos=trace.actual()[0], noise=eps_noise)
            instruction = scene['language']
            if condition == 'goalstep':
                instruction += ' Current step: ' + monitor.caption()
            elif reordered:
                instruction = monitor.caption()
            env.set_instruction(instruction=instruction)
            answer = client.predict_action(dict(image=images,state=state,lang=instruction,noise=eps_noise))
            if not answer.get('ok'):
                raise RuntimeError(str(answer))
            data = answer['data']
            assert data['noise_sha256'] == hashlib.sha256(eps_noise.tobytes()).hexdigest()
            actions = np.asarray(data['actions'])
            assert actions.shape==(50,14) and actions.dtype.kind=='f' and np.isfinite(actions).all()
            call = dict(instruction=instruction,step_index=monitor.k,command_index=len(commands),
                        noise_sha256=data['noise_sha256'])
            calls.append(call)
            for action in actions:
                if official.is_episode_end(env):
                    break
                before = np.asarray(obs['joint_action']['vector']).copy()
                trace.execute(action,before)
                states.append(before)
                commands.append(action.copy())
                k = monitor.k
                monitor.advance(env,len(commands))
                if goals:
                    goals.sample_first_grasp(expert['steps'],len(commands))
                    if monitor.k > k:
                        goals.record_grasp(k,expert['steps'][k]['frames'],len(commands))
                obs = env.get_obs()
                if condition != 'taskcmd' and monitor.k > k:
                    call.update(replan_at_command=len(commands),
                                discarded_tail=50 - (len(commands)-call['command_index']))
                    break
            atomic(root/'PROGRESS.json',dict(utc=now(),task=task,model=model,condition=condition,
                   episode=episode,executed_actions=len(commands),calls=len(calls),step_index=monitor.k))
        movie = recorder.finish(out/'evaluation.mp4')
        recorder = None
    finally:
        if recorder is not None:
            recorder.finish()
        physical = trace.save(out)
    np.savez_compressed(out/'trajectory.npz', commands=np.asarray(commands), states=np.asarray(states))
    native_end = bool(env.eval_success)
    video_audit, telemetry = verify_episode(out, scene, commands, states, native_end)
    official_success = (official_success_seen or bool(native_success())) if goals else native_end
    semantic = goals.report() if goals else {}
    if goals:
        semantic['planned_grasp_events'] = sum(f['verb']=='grasp' for s in expert['steps'] for f in s['frames'])
    schedule = 'fixed50' if condition == 'taskcmd' else 'step_advance_immediate_replan_v2'
    atomic(out/'step_state_trace.json',dict(trace=monitor.trace,expert_steps=expert['steps'],
            events=monitor.events,expert_log=expert['log'],protocol=schedule))
    row = dict(scene, **monitor.report(), complete=True,success=official_success,
               native_success=official_success,runner_terminal_success=native_end,semantic=semantic,
               model=model,interface=PANEL['models'][model]['interface'],checkpoint=meta['checkpoint'],
               actual_host=config['host'],condition=condition,replicate=0,steps=len(commands),calls=calls,
               policy_call_count=len(calls),step=meta['step'],execute_steps=50,horizon=50,denoise_steps=10,
               execution_schedule=schedule,noise_contract='numpy_seedsequence_42_scene_episode_call_v1',
               video=movie,video_audit=video_audit,telemetry_audit=telemetry,physical_trajectory=physical,
               finished_utc=now(),registration_sha256=meta['registration_sha256'])
    atomic(out/'result.json',row)
    atomic(out/'complete.json',row)

def main():
    config = read(os.environ['SEMANTIC_JOB'])
    condition,model,task = (config[k] for k in ('condition','model','task'))
    root = directory(condition,model,task)
    run_native.HERE = root
    ev,video,official = run_native.load_runtime('semantic-' + condition)
    client = ev.WebsocketClientPolicy('127.0.0.1',config['port'])
    try:
        meta = client.get_server_metadata()
        assert meta['checkpoint']==PANEL['models'][model]['checkpoint']
        assert meta['registration_sha256']==sha(root/'official_registration.json')
        assert meta['source_receipt_sha256']==sha(root/'official_launcher_ready.json')
        assert (meta['state_dim'],meta['control_dim'],meta['execute_steps'],meta['horizon'],meta['denoise_steps'])==(14,14,50,50,10)
        for scene in scenes(condition,task):
            episode = scene['episode']
            if episode not in config['episodes']:
                continue
            out = root/'episodes'/task/f'episode{episode:03d}'
            saved = read(out/'result.json')
            if saved.get('complete'):
                assert (saved['seed'],saved['condition'],saved['checkpoint'])==(scene['seed'],condition,meta['checkpoint'])
                continue
            out.mkdir(parents=True,exist_ok=True)
            prior = [p for p in out.iterdir() if p.name!='attempts']
            if prior:
                archive = out/'attempts'/str(time.time_ns())
                archive.mkdir(parents=True)
                for p in prior:
                    p.rename(archive/p.name)
            args,_ = official.load_task_args(dict(task_name=task,task_config='demo_clean',policy_name='semantic',ckpt_setting='30000'))
            args.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
            env = official.class_decorator(task)
            try:
                env.setup_demo(now_ep_num=episode,seed=scene['seed'],is_test=True,**copy.deepcopy(args))
                rollout(env,video,official,client,meta,config,scene,out)
            except Exception:
                atomic(out/'execution_error.json',dict(utc=now(),error=traceback.format_exc()))
                raise
            finally:
                official.safe_close_env(env,clear_cache=True)
    finally:
        client.close()

if __name__ == '__main__':
    main()
