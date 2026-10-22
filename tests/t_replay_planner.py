#!/usr/bin/env python3
"""R1 step_eval.py replay builds without the cuRobo planner (ReplayPlanner) reach exactly the states that replay
builds with the real planner reach: robot state at the start of every step, and the full replay's task success.
Also times both builds. Sim only (no policy).

  python t_replay_planner.py --task beat_block_hammer --episode 0
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'eval'))
import numpy as np  # noqa: E402

import eae_run  # noqa: E402
import step_annotate  # noqa: E402
import step_eval  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--task', default='beat_block_hammer')
parser.add_argument('--episode', type=int, default=0)
args = parser.parse_args()
sys.path.insert(0, str(eae_run.OFFICIAL))
from run_native import load_runtime  # noqa: E402

_, _, official = load_runtime('EAE-t_replay_planner')
scene = eae_run.scenes([args.task], [args.episode])[0]
taskargs, _ = official.load_task_args(dict(task_name=args.task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)


def build(patched, **extra):
    env = official.class_decorator(args.task)
    t0 = time.monotonic()
    with step_annotate.replay_planner() if patched else step_eval.contextlib.nullcontext():
        env.setup_demo(now_ep_num=args.episode, seed=scene['seed'], is_test=True, **dict(copy.deepcopy(taskargs), **extra))
    return env, time.monotonic()-t0


env, expert_build_s = build(False, need_plan=True)
log = []
step_annotate.instrument(env, [], log)
env.play_once()
assert env.plan_success and env.check_success()
paths = dict(left_joint_path=copy.deepcopy(env.left_joint_path), right_joint_path=copy.deepcopy(env.right_joint_path))
official.safe_close_env(env, clear_cache=True)


def replay(patched, stop_at):
    env, build_s = build(patched, need_plan=False, **paths)
    try:
        env.set_path_lst(dict(taskargs, need_plan=False, **paths))
        step_annotate.instrument(env, [], [], stop_at=stop_at)
        try:
            env.play_once(); stopped = False
        except step_annotate.StopReplay:
            stopped = True
        state = step_annotate.robot_state(env)
        qpos = np.asarray(env.get_obs()['joint_action']['vector'])
        success = None if stopped else bool(env.check_success())
        return dict(build_s=build_s, qpos=qpos, ee={a: np.asarray(state[f'{a}_ee']) for a in ('left', 'right')}, success=success,
                    planner=type(env.robot.left_planner).__name__)
    finally:
        official.safe_close_env(env, clear_cache=True)


rows, ok = [], True
for stop_at in [*range(1, len(log)), None]:
    a, b = replay(False, stop_at), replay(True, stop_at)
    diff = float(np.abs(a['qpos']-b['qpos']).max())
    same = diff == 0.0 and a['success'] == b['success'] and b['planner'] == 'ReplayPlanner' and (stop_at or b['success'])
    ok &= bool(same)
    rows.append(dict(stop_at=stop_at, qpos_diff=diff, success=[a['success'], b['success']], planner=[a['planner'], b['planner']],
                     build_s=[round(a['build_s'], 1), round(b['build_s'], 1)], passed=bool(same)))
    print(rows[-1], flush=True)
result = dict(task=args.task, episode=args.episode, steps=len(log), expert_build_s=expert_build_s, rows=rows, passed=ok)
(HERE/'t_replay_planner_results.json').write_text(json.dumps(result, indent=1)+'\n')
print('R1', 'PASS' if ok else 'FAIL')
