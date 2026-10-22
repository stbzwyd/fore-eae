"""E0: does the policy follow step-level instructions? One RoboTwin sim worker (launched by eae_launch.py --arm step).

For each official evaluation scene the expert plans the task once (instrumented as step_annotate.py), giving
its steps, their captions (step_captions.py) and the expert's state at the end of every step. Then for each
step k and each instruction condition the scene is rebuilt, the expert's planned joint paths are replayed up
to step k, and the policy runs from there with that one instruction for a budget of
max(--budget-min, 2 * expert frames of the step + 20) actions:

  task   : the scene's full task instruction (what the policy was trained on)
  step   : the true step caption
  arm / object / motion : a counterfactual caption of that kind (step_captions.Episode.counterfactuals)

All conditions of a (scene, step) share the noise stream, so they differ only in the instruction.
Step success (online, ends task/step rollouts early): every object the expert's step moved (> 2 cm) is within
4 cm of where the expert left it, the step's arms' grippers are open/closed as the expert left them, and if no
object moved, the arms' end effectors are within 4 cm of the expert's; a grasp also needs gripper-object
contact; the task's final step also succeeds on the task's own check_success. Counterfactual rollouts run the
whole budget; per-action end-effector/object traces are saved for the follow metrics (step_e0_report.py).
"""
import argparse
import contextlib
import copy
import gc
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np

import eae_run
import step_annotate
import step_captions
from step_artifacts import expert_identity, save_npz

MOVED, TOL = 0.02, 0.04
EXPERT_ATTEMPTS = 3
CONDITIONS = ('task', 'step', 'arm', 'object', 'motion')


def snapshot(env, objects):
    state = step_annotate.robot_state(env)
    poses = {o: step_annotate.position(getattr(env, o).get_pose()) for o in objects}
    return state, poses


def step_success(env, expert, frames, before, objects, final):
    """expert: the step's entry of the expert's move log (arms, actors_after, robot_after)."""
    state, poses = snapshot(env, objects)
    if final and env.check_success(): return True
    moved = [o for o in objects if np.linalg.norm(np.subtract(expert['actors_after'][o], before[o])) > MOVED]
    if any(np.linalg.norm(np.subtract(poses[o], expert['actors_after'][o])) > TOL for o in moved): return False
    for arm in expert['arms']:
        if state[f'{arm}_closed'] != expert['robot_after'][f'{arm}_closed']: return False
        if not moved and np.linalg.norm(np.subtract(state[f'{arm}_ee'], expert['robot_after'][f'{arm}_ee'])) > TOL: return False
    for f in frames:
        if f['verb'] == 'grasp' and not env.get_gripper_actor_contact_position(getattr(env, f['obj']).get_name()): return False
    return True


def step_noise(seed, episode, step, call):
    return np.random.default_rng(np.random.SeedSequence([43, seed, episode, step, call])).standard_normal((50, 32)).astype(np.float32)


def candidate_noise(seed, episode, step, call, count):
    """Candidate zero is exactly E0's stream; additional candidates never advance that stream."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError('candidates must be positive')
    return np.stack([step_noise(seed, episode, step, call)] + [
        np.random.default_rng(np.random.SeedSequence([43, seed, episode, step, call, r]))
        .standard_normal((50, 32)).astype(np.float32) for r in range(1, count)])


def sample_candidates(client, images, state, text, caption, noise):
    answer = client.predict_action(dict(image=images, state=state, lang=text, noise=noise, op='check'))
    if not answer.get('ok'): raise RuntimeError(str(answer))
    data = answer['data']
    assert data['noise_sha256'] == hashlib.sha256(noise.tobytes()).hexdigest()
    cands, check = np.asarray(data['actions']), np.asarray(data['check'])
    assert cands.shape == (len(noise), 50, 14) and np.isfinite(cands).all()
    assert check.shape == (len(noise), 3) and np.isfinite(check).all()
    answer = client.predict_action(dict(image=images, state=state, lang=caption, actions=cands, op='score'))
    if not answer.get('ok'): raise RuntimeError(str(answer))
    check_true = np.asarray(answer['data']['check'])
    assert check_true.shape == check.shape and np.isfinite(check_true).all()
    return cands, check, check_true


def instructions(scene, steps, k, conditions):
    """condition -> (instruction, its semantic frames; None for the task instruction)."""
    out = {}
    for c in conditions:
        if c == 'task': out[c] = scene['language'], None
        elif c == 'step': out[c] = steps[k]['caption'], steps[k]['frames']
        else:
            pool = [cf for cf in steps[k]['counterfactuals'] if cf['kind'] == c]
            if pool:
                cf = pool[np.random.default_rng(np.random.SeedSequence([44, scene['seed'], k, CONDITIONS.index(c)])).integers(len(pool))]
                out[c] = cf['caption'], cf['frames']
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out_root, execute = Path(spec['out']), spec.get('execute', 25)
    conditions = spec.get('conditions', list(CONDITIONS))
    sys.path.insert(0, str(eae_run.OFFICIAL))
    from run_native import load_runtime
    ev, _, official = load_runtime(f"EAE-{spec['name']}-{args.shard}")
    client = ev.WebsocketClientPolicy('127.0.0.1', args.port)
    meta = client.get_server_metadata()
    assert meta['checkpoint'] == spec['checkpoint'] and meta['variant'] == spec['variant'], meta
    if spec.get('candidates') is not None:
        assert meta.get('check'), 'step candidates require a check-token server'
        assert spec['candidates'] > 0 and spec.get('select') in ('score', 'random', 'first')
    status = out_root/f'worker{args.shard}.json'
    completed = 0
    try:
        for index, scene in enumerate(eae_run.scenes(spec['tasks'], spec['episodes'], spec.get('scene_panel'))):
            if index % args.num_shards != args.shard: continue
            task, episode = scene['task'], scene['episode']
            out = out_root/task/f'episode{episode:03d}'
            if (out/'result.json').exists():
                completed += 1; continue
            out.mkdir(parents=True, exist_ok=True)
            taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
            taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
            started = time.monotonic()

            def build(**extra):
                env = official.class_decorator(task)
                replay = not extra.get('need_plan', True)
                with step_annotate.replay_planner() if replay else contextlib.nullcontext():
                    env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **dict(copy.deepcopy(taskargs), **extra))
                assert not replay or isinstance(env.robot.left_planner, step_annotate.ReplayPlanner), 'replay build kept the motion planner'
                return env

            try:
                # 1. expert plan with step log (cuRobo planning is not deterministic: an accepted scene's plan can fail).
                # Kept with the rollouts done so far, so a restarted worker resumes the scene on the same plan.
                cache = out/'expert.pkl'
                if cache.exists():
                    initial, log, paths, expert_s = pickle.loads(cache.read_bytes())
                else:
                    t0 = time.monotonic()
                    for attempt in range(EXPERT_ATTEMPTS):
                        env = build(need_plan=True)
                        try:
                            initial = step_annotate.actors(env); frames, log = [], []
                            step_annotate.instrument(env, frames, log)
                            env.play_once()
                            expert_ok = bool(env.plan_success and env.check_success())
                            paths = dict(left_joint_path=copy.deepcopy(env.left_joint_path), right_joint_path=copy.deepcopy(env.right_joint_path))
                        finally:
                            official.safe_close_env(env, clear_cache=True)
                        if expert_ok: break
                    expert_s = time.monotonic()-t0
                    if not expert_ok:
                        eae_run.atomic(out/'result.json', dict(scene, name=spec['name'], variant=spec['variant'], checkpoint=spec['checkpoint'],
                                                               skipped=f'expert failed {EXPERT_ATTEMPTS} plans', rollouts=[],
                                                               expert_s=expert_s, complete=True, elapsed_s=time.monotonic()-started))
                        completed += 1; continue
                    cache.with_suffix('.tmp').write_bytes(pickle.dumps((initial, log, paths, expert_s)))
                    cache.with_suffix('.tmp').replace(cache)
                steps = step_captions.Episode(task, dict(actors=initial, steps=log)).steps()
                provenance = expert_identity(out, out_root) if spec.get('candidates') is not None else {}
                objects = [o for o in initial if o not in step_captions.SCENERY]
                rows = json.loads((out/'rows.json').read_text()) if (out/'rows.json').exists() else []
                finished = {(r['step'], r['condition']) for r in rows}
                for k, step in enumerate(steps):
                    before = {o: a['xyz'] for o, a in initial.items()} if k == 0 else log[k-1]['actors_after']
                    budget = max(spec.get('budget_min', 40), 2*(step['end']-step['start'])+20)
                    for condition, (text, text_frames) in instructions(scene, steps, k, conditions).items():
                        if (k, condition) in finished: continue
                        eae_run.atomic(status, dict(phase='rollout', task=task, episode=episode, step=k, condition=condition,
                                                    completed=completed, time=time.time()))
                        # 2. replay the expert's plan to the start of step k
                        t0 = time.monotonic()
                        env = build(need_plan=False, **paths)
                        try:
                            env.set_path_lst(dict(taskargs, need_plan=False, **paths))
                            replay = []
                            step_annotate.instrument(env, [], replay, stop_at=k)
                            try:
                                env.play_once(); raise RuntimeError(f'replay finished before step {k}')
                            except step_annotate.StopReplay:
                                pass
                            start_state, _ = snapshot(env, objects)
                            drift = 0.0 if k == 0 else max(np.linalg.norm(np.subtract(start_state[f'{a}_ee'], log[k-1]['robot_after'][f'{a}_ee']))
                                                           for a in ('left', 'right'))
                            # 3. the policy, from the step's start state, under one instruction
                            t1 = time.monotonic()
                            obs = env.get_obs(); calls, trace, first, success_at = 0, [], None, None
                            records = {key: [] for key in ('cands', 'check', 'check_true', 'chosen', 'call_start', 'call_executed')}
                            own = condition in ('task', 'step')  # counterfactual rollouts use the whole budget
                            done = lambda: len(trace) >= budget or env.eval_success or (own and success_at is not None)
                            while not done():
                                images = [np.asarray(obs['observation'][c]['rgb']) for c in eae_run.CAMERAS]
                                if spec.get('candidates') is not None:
                                    noise = candidate_noise(scene['seed'], episode, k, calls, spec['candidates'])
                                    cands, check, check_true = sample_candidates(client, images,
                                        np.asarray(obs['joint_action']['vector']), text, step['caption'], noise)
                                    chosen = eae_run.select(spec['select'], cands[:, :execute], check, [scene['seed'], episode, k, calls])
                                    for key, value in dict(cands=cands, check=check, check_true=check_true,
                                                           chosen=chosen, call_start=len(trace)).items():
                                        records[key].append(value)
                                    actions = cands[chosen]
                                else:
                                    noise = step_noise(scene['seed'], episode, k, calls)
                                    answer = client.predict_action(dict(image=images, state=np.asarray(obs['joint_action']['vector']),
                                                                        lang=text, noise=noise))
                                    if not answer.get('ok'): raise RuntimeError(str(answer))
                                    actions = np.asarray(answer['data']['actions'])
                                    assert answer['data']['noise_sha256'] == hashlib.sha256(noise.tobytes()).hexdigest()
                                assert actions.shape == (50, 14) and np.isfinite(actions).all()
                                first = actions if first is None else first
                                calls += 1
                                for action in actions[:execute]:
                                    env.take_action(action, action_type='qpos')
                                    state, poses = snapshot(env, objects)
                                    ok = step_success(env, log[k], step['frames'], before, objects, k == len(steps)-1)
                                    trace.append(dict(state=state, poses=poses, ok=ok))
                                    if ok and success_at is None: success_at = len(trace)
                                    if done(): break
                                if spec.get('candidates') is not None:
                                    records['call_executed'].append(len(trace)-records['call_start'][-1])
                                obs = env.get_obs()
                        finally:
                            official.safe_close_env(env, clear_cache=True)
                            del env; gc.collect()  # release the closed scene's render resources now
                        tag = f'step{k}_{condition}'
                        save_npz(out/f'{tag}.npz', first_chunk=first.astype(np.float32),
                                            ee=np.asarray([[t['state']['left_ee'], t['state']['right_ee']] for t in trace], np.float32),
                                            closed=np.asarray([[t['state']['left_closed'], t['state']['right_closed']] for t in trace]),
                                            objects=np.asarray([[t['poses'][o] for o in objects] for t in trace], np.float32),
                                            ok=np.asarray([t['ok'] for t in trace]),
                                            **({key: np.asarray(value) for key, value in records.items()} if spec.get('candidates') is not None else {}))
                        rows.append(dict(step=k, condition=condition, instruction=text, instruction_frames=text_frames, caption=step['caption'], frames=step['frames'],
                                         expert_frames=step['end']-step['start'], budget=budget, actions=len(trace), calls=calls,
                                         success=success_at is not None, success_at=success_at, replay_drift=drift,
                                         start=start_state, replay_s=t1-t0, rollout_s=time.monotonic()-t1, **provenance))
                        eae_run.atomic(out/'rows.json', rows)
                eae_run.atomic(out/'result.json', dict(scene, name=spec['name'], variant=spec['variant'], checkpoint=spec['checkpoint'],
                                                       execute=execute, objects=objects, steps=steps,
                                                       expert=[dict(robot_after=s['robot_after'], actors_after=s['actors_after']) for s in log],
                                                       rollouts=rows, expert_s=expert_s, complete=True, elapsed_s=time.monotonic()-started, **provenance))
                completed += 1
            except BaseException:
                eae_run.atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
                raise
        eae_run.atomic(status, dict(phase='complete', completed=completed, time=time.time()))
    finally:
        client.close()


if __name__ == '__main__':
    main()
