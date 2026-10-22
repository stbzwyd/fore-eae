"""E5 first-chunk oracle: replay the same expert prefix separately for every candidate.

Launched by eae_launch.py --arm step --worker step_oracle.py --candidates 16 --select score.
Generation is cached before execution; each completed candidate is committed separately for resumption.
The labels use E0's post-action trace convention and follow() without alteration.
"""
import argparse
import contextlib
import copy
import gc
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
from step_artifacts import digest, save_npz
from step_e0_report import follow
from step_eval import EXPERT_ATTEMPTS, candidate_noise, instructions, sample_candidates, snapshot, step_success


def expert_plan(out, build, official):
    cache = out/'expert.pkl'
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    started = time.monotonic()
    for _ in range(EXPERT_ATTEMPTS):
        env = build(need_plan=True)
        try:
            initial = step_annotate.actors(env)
            log = []
            step_annotate.instrument(env, [], log)
            env.play_once()
            ok = bool(env.plan_success and env.check_success())
            paths = dict(left_joint_path=copy.deepcopy(env.left_joint_path), right_joint_path=copy.deepcopy(env.right_joint_path))
        finally:
            official.safe_close_env(env, clear_cache=True)
            del env; gc.collect()
        if ok:
            value = initial, log, paths, time.monotonic()-started
            tmp = cache.with_suffix('.partial'); tmp.write_bytes(pickle.dumps(value)); tmp.replace(cache)
            return value
    return None


def replay_start(build, official, taskargs, paths, k):
    env = build(need_plan=False, **paths)
    try:
        env.set_path_lst(dict(taskargs, need_plan=False, **paths))
        step_annotate.instrument(env, [], [], stop_at=k)
        try:
            env.play_once()
        except step_annotate.StopReplay:
            return env
        raise RuntimeError(f'replay finished before step {k}')
    except BaseException:
        official.safe_close_env(env, clear_cache=True)
        raise


def run_condition(out, scene, step, k, steps, condition, text, text_frames, objects, initial, log,
                  build, official, taskargs, paths, client, count):
    tag = f'step{k}_{condition}'
    path = out/f'{tag}.json'
    partial = out/f'{tag}.partial.json'
    if path.exists():
        return json.loads(path.read_text())
    before = {o: a['xyz'] for o, a in initial.items()} if k == 0 else log[k-1]['actors_after']
    generation = out/f'{tag}_candidates.npz'
    if not generation.exists():
        env = replay_start(build, official, taskargs, paths, k)
        try:
            obs = env.get_obs()
            images = [np.asarray(obs['observation'][c]['rgb']) for c in eae_run.CAMERAS]
            state = np.asarray(obs['joint_action']['vector'])
            noise = candidate_noise(scene['seed'], scene['episode'], k, 0, count)
            cands, check, check_true = sample_candidates(client, images, state, text, step['caption'], noise)
            start, poses = snapshot(env, objects)
            save_npz(generation, cands=cands, check=check, check_true=check_true, state=state,
                     start_ee=np.asarray([start[f'{a}_ee'] for a in ('left', 'right')]),
                     start_objects=np.asarray([poses[o] for o in objects]))
        finally:
            official.safe_close_env(env, clear_cache=True)
            del env; gc.collect()
    with np.load(generation) as archive:
        generated = dict(archive)
    row = dict(step=k, condition=condition, instruction=text, instruction_frames=text_frames,
               caption=step['caption'], frames=step['frames'], candidates=[], complete=False)
    if partial.exists(): row = json.loads(partial.read_text())
    assert generated['cands'].shape == (count, 50, 14)
    for i in range(len(row['candidates']), count):
        started = time.monotonic()
        env = replay_start(build, official, taskargs, paths, k)
        try:
            start, poses = snapshot(env, objects)
            ee0 = np.asarray([start[f'{a}_ee'] for a in ('left', 'right')])
            obj0 = np.asarray([poses[o] for o in objects])
            reset_drift = max(float(np.linalg.norm(ee0-generated['start_ee'], axis=-1).max()),
                              float(np.linalg.norm(obj0-generated['start_objects'], axis=-1).max()) if len(objects) else 0.)
            # A drifting replay is not a valid oracle comparison. Retrying preserves the sampled chunks.
            if reset_drift > 0.005:
                raise RuntimeError(f'candidate {i} replay drift {reset_drift:.6f} m exceeds 5 mm')
            trace = []
            env.step_lim = max(env.step_lim, env.take_action_cnt+51)
            for action in generated['cands'][i]:
                # RoboTwin's success latch otherwise makes later take_action calls no-ops.
                # Oracle uses a fixed horizon even when the original task succeeds early.
                env.eval_success = False
                env.take_action(action, action_type='qpos')
                state, poses = snapshot(env, objects)
                ok = step_success(env, log[k], step['frames'], before, objects, k == len(steps)-1)
                trace.append(dict(state=state, poses=poses, ok=ok))
            data = dict(ee=np.asarray([[t['state']['left_ee'], t['state']['right_ee']] for t in trace], np.float32),
                        closed=np.asarray([[t['state']['left_closed'], t['state']['right_closed']] for t in trace]),
                        objects=np.asarray([[t['poses'][o] for o in objects] for t in trace], np.float32),
                        ok=np.asarray([t['ok'] for t in trace]))
            arm_f, object_f = follow(row, data, objects)
            label = arm_f if condition == 'arm' else object_f
            save_npz(out/f'{tag}_candidate{i:02d}.npz', **data)
            row['candidates'].append(dict(index=i, follow=None if label is None else bool(label),
                arm_follow=None if arm_f is None else bool(arm_f), object_follow=None if object_f is None else bool(object_f),
                demo_step=bool(data['ok'].any()), score_inst=float(generated['check'][i, 0]),
                score_true=float(generated['check_true'][i, 0]), check=generated['check'][i].tolist(),
                check_true=generated['check_true'][i].tolist(), actions=len(trace), replay_drift=reset_drift,
                elapsed_s=time.monotonic()-started))
            eae_run.atomic(partial, row)
        finally:
            official.safe_close_env(env, clear_cache=True)
            del env; gc.collect()
    row['complete'] = True
    row['success'] = any(c['demo_step'] for c in row['candidates'])
    eae_run.atomic(path, row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    root, count = Path(spec['out']), spec['candidates']
    conditions = spec.get('conditions', ['arm', 'object'])
    assert set(conditions) <= {'arm', 'object'} and count > 0
    sys.path.insert(0, str(eae_run.OFFICIAL))
    from run_native import load_runtime
    ev, _, official = load_runtime(f"EAE-{spec['name']}-{args.shard}")
    client = ev.WebsocketClientPolicy('127.0.0.1', args.port)
    meta = client.get_server_metadata()
    assert meta['checkpoint'] == spec['checkpoint'] and meta['variant'] == spec['variant'] and meta.get('check'), meta
    status, completed = root/f'worker{args.shard}.json', 0
    try:
        for index, scene in enumerate(eae_run.scenes(spec['tasks'], spec['episodes'], spec.get('scene_panel'))):
            if index % args.num_shards != args.shard: continue
            task, episode = scene['task'], scene['episode']
            out = root/task/f'episode{episode:03d}'
            if (out/'result.json').exists():
                completed += 1; continue
            out.mkdir(parents=True, exist_ok=True)
            taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
            taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)

            def build(**extra):
                env = official.class_decorator(task)
                with step_annotate.replay_planner() if not extra.get('need_plan', True) else contextlib.nullcontext():
                    env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **dict(copy.deepcopy(taskargs), **extra))
                assert extra.get('need_plan', True) or isinstance(env.robot.left_planner, step_annotate.ReplayPlanner)
                return env

            started = time.monotonic()
            try:
                plan = expert_plan(out, build, official)
                if plan is None:
                    eae_run.atomic(out/'result.json', dict(scene, skipped=f'expert failed {EXPERT_ATTEMPTS} plans', rollouts=[], complete=True))
                    completed += 1; continue
                initial, log, paths, expert_s = plan
                steps = step_captions.Episode(task, dict(actors=initial, steps=log)).steps()
                objects = [o for o in initial if o not in step_captions.SCENERY]
                rows = []
                for k, step in enumerate(steps[:spec.get('max_steps', 3)]):
                    for condition, (text, frames) in instructions(scene, steps, k, conditions).items():
                        eae_run.atomic(status, dict(phase='oracle', task=task, episode=episode, step=k, condition=condition,
                                                   completed=completed, time=time.time()))
                        rows.append(run_condition(out, scene, step, k, steps, condition, text, frames, objects, initial, log,
                                                  build, official, taskargs, paths, client, count))
                eae_run.atomic(out/'result.json', dict(scene, name=spec['name'], variant=spec['variant'], checkpoint=spec['checkpoint'],
                    objects=objects, steps=steps, rollouts=rows, expert_sha256=digest(out/'expert.pkl'), expert_s=expert_s,
                    complete=True, elapsed_s=time.monotonic()-started))
                completed += 1
            except BaseException:
                eae_run.atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
                raise
        eae_run.atomic(status, dict(phase='complete', completed=completed, time=time.time()))
    finally:
        client.close()


if __name__ == '__main__':
    main()
