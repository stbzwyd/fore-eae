#!/usr/bin/env python3
"""L1 Does one sim process survive many env rebuilds (as step_eval.py does: a replay build + get_obs per step and
condition)? Rebuilds one training demo scene --builds times, rendering one observation each, and logs this process's
GPU memory. E0 workers died with 'cannot create buffer' in camera.take_picture after a few scenes.

  python t_rebuild_leak.py --task blocks_ranking_size --builds 300
"""
import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'eval'))
import eae_run  # noqa: E402
import step_annotate  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--task', default='blocks_ranking_size')
parser.add_argument('--builds', type=int, default=300)
args = parser.parse_args()
sys.path.insert(0, str(eae_run.OFFICIAL))
from run_native import load_runtime  # noqa: E402

_, _, official = load_runtime('EAE-t_rebuild_leak')
taskargs, _ = official.load_task_args(dict(task_name=args.task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False, need_plan=False)
traj = pickle.loads((step_annotate.TRAJ/args.task/'_traj_data/episode0.pkl').read_bytes())
seed = int((step_annotate.TRAJ/args.task/'seed.txt').read_text().split()[0])
paths = dict(left_joint_path=traj['left_joint_path'], right_joint_path=traj['right_joint_path'])


def gpu_mib():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return sum(int(m) for p, m in (line.split(', ') for line in out.splitlines()) if int(p) == os.getpid())


rows, error = [], None
t0 = time.monotonic()
for b in range(args.builds):
    try:
        env = official.class_decorator(args.task)
        try:
            with step_annotate.replay_planner():
                env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **dict(copy.deepcopy(taskargs), **copy.deepcopy(paths)))
            env.get_obs()
        finally:
            official.safe_close_env(env, clear_cache=True)
    except Exception as e:
        error = f'build {b}: {type(e).__name__}: {e}'
        print(error, flush=True)
        break
    if b % 10 == 0:
        rows.append(dict(build=b, gpu_mib=gpu_mib(), s=round(time.monotonic()-t0, 1)))
        print(rows[-1], flush=True)
result = dict(task=args.task, builds=args.builds, rows=rows, error=error, passed=error is None)
(HERE/'t_rebuild_leak_results.json').write_text(json.dumps(result, indent=1)+'\n')
print('L1', 'PASS' if error is None else 'FAIL')
