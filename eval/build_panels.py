"""Expert-accepted RoboTwin scenes for training rollouts, disjoint from the official evaluation scenes.

Same acceptance as the official panels (evaluate.scene_panel: stable setup + checked expert rollout succeeds,
instruction from build_instruction), but seeds start at --seed (default 200000; official panels use 100000+).

  python build_panels.py --tasks @dev_8.txt --scenes 50 --gpu 1 --out scene_panels/train_s200000

One sim process per task; panels are written as <out>/<task>.json and resumed from <out>/<task>.partial.json.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import eae_launch

HERE = Path(__file__).resolve().parent


def worker(args):
    import numpy as np
    sys.path.insert(0, str(eae_launch.FORE/'v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'))
    from run_native import load_runtime
    _, _, official = load_runtime(f'EAE-panel-{args.task}')
    from fore_robotwin_expert import checked_expert_rollout, ExpertSceneRejection
    from envs.utils.create_actor import UnStableError
    taskargs, _ = official.load_task_args(dict(task_name=args.task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
    taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
    final, partial = args.out/f'{args.task}.json', args.out/f'{args.task}.partial.json'
    state = json.loads(partial.read_text()) if partial.exists() else dict(accepted=[], rejected=[], next_seed=args.seed)
    while len(state['accepted']) < args.scenes:
        seed = state['next_seed']
        assert seed < args.seed + 50*args.scenes, 'scene budget exhausted'
        env = official.class_decorator(args.task)
        try:
            env.setup_demo(now_ep_num=len(state['accepted']), seed=seed, is_test=True, **copy.deepcopy(taskargs))
            info = checked_expert_rollout(env)
            if not (env.plan_success and env.check_success()): raise ExpertSceneRejection('expert unsuccessful')
            np.random.seed(seed); random.seed(seed)
            state['accepted'].append(dict(seed=seed, language=official.build_instruction(taskargs, info, taskargs['eval_instruction'], 100)))
        except (UnStableError, ExpertSceneRejection) as error:
            state['rejected'].append(dict(seed=seed, reason=type(error).__name__, message=str(error)))
        finally:
            official.safe_close_env(env, clear_cache=True)
        state['next_seed'] = seed+1
        eae_launch.atomic(partial, state)
    eae_launch.atomic(final, dict(state, complete=True, task=args.task, protocol='clean', first_seed=args.seed,
                                  source='official_expert_acceptance (eval/build_panels.py)'))
    partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', help='comma list or @file (launcher)')
    parser.add_argument('--task', help='single task (worker)')
    parser.add_argument('--scenes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=200000)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.task:
        return worker(args)
    tasks = Path(args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
    (args.out/'logs').mkdir(parents=True, exist_ok=True)
    env = eae_launch.sim_environment(eae_launch.clean_environment(), args.gpu)
    children = {}
    for task in tasks:
        if (args.out/f'{task}.json').exists(): continue
        cache = Path('/tmp/eae_eval_cache/panels')/task; cache.mkdir(parents=True, exist_ok=True)
        with (args.out/'logs'/f'{task}.log').open('a') as log:
            children[task] = subprocess.Popen(
                [str(eae_launch.SIM), '-B', '-u', __file__, '--task', task, '--scenes', str(args.scenes), '--seed', str(args.seed),
                 '--out', str(args.out)], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                env=dict(env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache)))
    while any(c.poll() is None for c in children.values()):
        time.sleep(30)
    print(json.dumps({t: c.returncode for t, c in children.items()}))


if __name__ == '__main__':
    main()
