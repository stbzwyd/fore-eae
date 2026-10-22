"""Held-out step check data: rendered expert replays of scenes the check tokens were not trained on.

  e0    : the official evaluation scenes of E0 (results/e0_b0_dev8, seeds 100000+), replaying the expert plan that
          step_eval.py stored (expert.pkl)
  train : training demos (data/robotwin_traj, as step_annotate.py), the control for the same pipeline

The replay is step_annotate.py's (need_plan=False, ReplayPlanner, instrumented moves); every --stride-th frame
also saves the three camera images (the frame's observation, as collect_data.py records it). Per scene
<out>/<task>/episodeNNN.npz: qpos (frames, 14) of every frame, shot_frames, head/left/right (shots, H, W, 3) uint8;
episodeNNN.json: the steps with captions and counterfactuals (step_captions.Episode(...).steps(merge=True), as the
training captions), the scene and the replay check. ck_heldout_eval.py builds the check samples.

  python ck_heldout_data.py --source e0 --tasks @dev_8.txt --episodes 0-19 --gpus 0-3 --num-shards 8 --out results/ck_heldout/e0
"""
import argparse
import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

import eae_launch
import eae_run
import step_annotate
import step_captions

HERE = Path(__file__).resolve().parent


def scene_list(args):
    if args.source == 'e0':
        return eae_run.scenes(args.tasks, args.episodes)
    out = []
    for task in args.tasks:
        seeds = [int(s) for s in (step_annotate.TRAJ/task/'seed.txt').read_text().split()]
        out += [dict(task=task, episode=i, seed=seeds[i]) for i in args.episodes]
    return out


def replay(official, args, scene, stride):
    import numpy as np
    task, episode = scene['task'], scene['episode']
    taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
    if args.source == 'e0':  # as step_eval.py's replay builds
        _, expert_log, paths, _ = pickle.loads((Path(args.e0)/task/f'episode{episode:03d}'/'expert.pkl').read_bytes())
        taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
        setup = dict(now_ep_num=episode, seed=scene['seed'], is_test=True)
    else:  # as step_annotate.py's worker
        traj = pickle.loads((step_annotate.TRAJ/task/'_traj_data'/f'episode{episode}.pkl').read_bytes())
        paths, expert_log = dict(left_joint_path=traj['left_joint_path'], right_joint_path=traj['right_joint_path']), None
        taskargs.update(render_freq=0, save_data=False, eval_mode=False, eval_video_log=False)
        setup = dict(now_ep_num=episode, seed=scene['seed'])
    env = official.class_decorator(task)
    frames, log, shots = [], [], {}
    try:
        with step_annotate.replay_planner():
            env.setup_demo(**setup, **dict(copy.deepcopy(taskargs), need_plan=False, **paths))
        env.set_path_lst(dict(taskargs, need_plan=False, **paths))
        initial = step_annotate.actors(env)
        step_annotate.instrument(env, frames, log)
        count = env._take_picture

        def take_picture():
            if env.FRAME_IDX % stride == 0:
                obs = env.get_obs()
                shots[env.FRAME_IDX] = [np.asarray(obs['observation'][c]['rgb'], np.uint8) for c in eae_run.CAMERAS]
            count()

        env._take_picture = take_picture
        env.play_once()
        success = bool(env.plan_success and env.check_success())
    finally:
        official.safe_close_env(env, clear_cache=True)
    check = dict(success=success, moves=len(log), frames=len(frames))
    if expert_log is not None:  # the replay retraces the stored plan
        check.update(expert_moves=len(expert_log), max_ee_drift=max(
            (float(np.linalg.norm(np.subtract(a['robot_after'][f'{arm}_ee'], b['robot_after'][f'{arm}_ee'])))
             for a, b in zip(log, expert_log) for arm in ('left', 'right')), default=0.0))
    steps = step_captions.Episode(task, dict(actors=initial, steps=log)).steps(merge=True)
    keys = sorted(shots)
    arrays = dict(qpos=np.stack(frames).astype(np.float32), shot_frames=np.asarray(keys, np.int64),
                  **{name: np.stack([shots[k][i] for k in keys]) for i, name in enumerate(('head', 'left', 'right'))})
    return arrays, dict(scene, source=args.source, stride=stride, steps=steps, check=check)


def worker(args):
    import numpy as np
    sys.path.insert(0, str(eae_run.OFFICIAL))
    from run_native import load_runtime
    _, _, official = load_runtime(f'EAE-ckheldout-{args.source}-{args.shard}')
    for index, scene in enumerate(scene_list(args)):
        if index % args.num_shards != args.shard: continue
        out = args.out/scene['task']/f"episode{scene['episode']:03d}"
        path = lambda suffix: out.with_name(out.name+suffix)
        if path('.json').exists(): continue
        started = time.monotonic()
        try:
            arrays, meta = replay(official, args, scene, args.stride)
        except Exception:
            eae_run.atomic(path('.error.json'), dict(scene, error=traceback.format_exc()))
            print(json.dumps(dict(task=scene['task'], episode=scene['episode'], error=True)), flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path('.partial.npz'), **arrays)
        path('.partial.npz').replace(path('.npz'))
        eae_run.atomic(path('.json'), dict(meta, elapsed_s=time.monotonic()-started))
        print(json.dumps(dict(task=scene['task'], episode=scene['episode'], shots=len(arrays['shot_frames']), **meta['check'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('e0', 'train'), required=True)
    parser.add_argument('--tasks', required=True, help='comma list or @file')
    parser.add_argument('--episodes', default='0-19')
    parser.add_argument('--stride', type=int, default=10)
    parser.add_argument('--e0', type=Path, default=HERE/'results/e0_b0_dev8')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--shard', type=int, default=None, help='worker')
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.tasks = Path(args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
    args.episodes = eae_launch.int_list(args.episodes)
    if args.shard is not None:
        return worker(args)
    (args.out/'logs').mkdir(parents=True, exist_ok=True)
    gpus, base, children = eae_launch.int_list(args.gpus), eae_launch.clean_environment(), []
    for shard in range(args.num_shards):
        cache = Path('/tmp/eae_eval_cache/ckheldout')/f'{args.source}.{shard}'; cache.mkdir(parents=True, exist_ok=True)
        env = eae_launch.sim_environment(base, gpus[shard % len(gpus)])
        with (args.out/'logs'/f'worker{shard}.log').open('a') as log:
            children.append(subprocess.Popen(
                [str(eae_launch.SIM), '-B', '-u', __file__, '--source', args.source, '--tasks', ','.join(args.tasks),
                 '--episodes', ','.join(map(str, args.episodes)), '--stride', str(args.stride), '--e0', str(args.e0),
                 '--out', str(args.out), '--num-shards', str(args.num_shards), '--shard', str(shard)],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                env=dict(env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache))))
    codes = [c.wait() for c in children]
    done = sorted(args.out.glob('*/episode*[0-9].json'))
    errors = sorted(args.out.glob('*/episode*.error.json'))
    eae_run.atomic(args.out/'complete.json', dict(codes=codes, scenes=len(done), errors=[str(e) for e in errors]))
    print(json.dumps(dict(codes=codes, scenes=len(done), errors=len(errors))))


if __name__ == '__main__':
    main()
