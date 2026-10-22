"""Step boundaries of the official RoboTwin training demos, from a replay of the stored expert trajectories.

The demos were recorded by scripts/collect_data.py: setup_demo(seed=seed.txt[i]) then play_once() replaying
_traj_data/episode{i}.pkl (need_plan=False), saving one frame per _take_picture call. We repeat exactly that
replay without rendering: _take_picture only counts frames and records qpos (so frame f here is hdf5 frame f
and LeRobot frame f of the episode), and every task-level self.move(...) call becomes one step, labelled
with the primitives (grasp_actor, place_actor, move_by_displacement, ...) that built its actions.

  python step_annotate.py --tasks @dev_8.txt --gpus 0-7 --out step_annotations/clean50

Each task is split over --num-shards processes (<out>/shards/), merged when all are done. Writes <out>/<task>.json (per episode: seed, frames, steps, scene actors, info) and <out>/<task>_qpos.npz
(per-frame replay qpos, checked against the recorded joint_action/vector by check_step_annotations.py).
"""
import argparse
import contextlib
import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

import eae_launch

HERE = Path(__file__).resolve().parent
TRAJ = HERE.parent/'data/robotwin_traj'  # seed.txt + _traj_data/episode{i}.pkl from the official clean_50 archives
PRIMITIVES = ('grasp_actor', 'place_actor', 'move_by_displacement', 'move_to_pose', 'close_gripper', 'open_gripper',
              'back_to_origin')


def position(pose):
    """xyz of a sapien.Pose, a 7-vector or a 4x4 matrix; None if it is none of these."""
    import numpy as np
    if hasattr(pose, 'p'): return [float(v) for v in pose.p]
    a = np.asarray(pose, dtype=float)
    if a.shape == (4, 4): return a[:3, 3].tolist()
    return a[:3].tolist() if a.ndim == 1 and len(a) >= 3 else None


def actors(env):
    """Scene objects by task attribute name (hammer, block, target_box, ...), with model name and position."""
    out = {}
    for key, value in vars(env).items():
        if key.startswith('_') or key == 'robot' or not (hasattr(value, 'get_pose') and hasattr(value, 'get_name')):
            continue
        try: out[key] = dict(model=str(value.get_name()), xyz=position(value.get_pose()))
        except Exception: pass
    return out


class StopReplay(Exception):
    """Raised by an instrumented move() to leave the scene at the start of a step (step_eval.py)."""


def robot_state(env):
    import numpy as np
    return {f'{arm}_ee': np.asarray(env.get_arm_pose(arm), float)[:3].tolist() for arm in ('left', 'right')} | {
        'left_closed': bool(env.is_left_gripper_close()), 'right_closed': bool(env.is_right_gripper_close())}


def instrument(env, frames, steps, stop_at=None):
    """Count frames instead of saving them; log each task-level move() with the primitives that built it.
    stop_at=k raises StopReplay when move number k (0-based) is about to run."""
    import numpy as np
    pending, depth = [], [0]
    names = {id(v): k for k, v in vars(env).items() if hasattr(v, 'get_pose') and hasattr(v, 'get_name')}

    def take_picture():
        frames.append(np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), np.float32))
        env.FRAME_IDX += 1

    def wrap(name, original):
        def primitive(*args, **kwargs):
            depth[0] += 1
            try: result = original(*args, **kwargs)
            finally: depth[0] -= 1
            if depth[0] == 0:
                call = dict(kwargs)
                actor = call.pop('actor', args[0] if args and id(args[0]) in names else None)
                if actor is not None and args and args[0] is actor: args = args[1:]
                arm = call.pop('arm_tag', args[0] if args else None)
                entry = dict(primitive=name, arm=str(result[0] if result and result[0] is not None else arm))
                if actor is not None:
                    entry.update(actor=names.get(id(actor)), actor_xyz=position(actor.get_pose()))
                if 'target_pose' in call: entry['target_xyz'] = position(call.pop('target_pose'))
                for key in ('x', 'y', 'z', 'move_axis', 'is_open', 'pos', 'gripper_pos', 'pre_grasp_dis', 'grasp_dis', 'pre_dis', 'dis'):
                    if key in call: entry[key] = call[key] if isinstance(call[key], (str, bool)) else float(call[key])
                pending.append(entry)
            return result
        return primitive

    for name in PRIMITIVES:
        setattr(env, name, wrap(name, getattr(env, name)))
    original_move = env.move

    def move(*args, **kwargs):
        prims = pending[:]; pending.clear()
        if stop_at is not None and len(steps) == stop_at:
            raise StopReplay(stop_at)
        arms = [str(a[0]) for a in args[:2] if isinstance(a, tuple) and a[0] is not None]
        start = env.FRAME_IDX
        result = original_move(*args, **kwargs)
        steps.append(dict(start=start, end=env.FRAME_IDX, arms=arms, primitives=prims,
                          raw=[[a.action for a in arm[1]] for arm in args[:2] if isinstance(arm, tuple)] if not prims else None,
                          plan_success=bool(env.plan_success), actors_after={k: v['xyz'] for k, v in actors(env).items()},
                          robot_after=robot_state(env)))
        return result

    env.move = move
    env._take_picture = take_picture


class ReplayPlanner:
    """Stands in for the cuRobo planner in replay builds (need_plan=False: stored joint paths), which skip its
    construction and warmup (most of a build). Replay only interpolates grippers (as CuroboPlanner.plan_grippers)
    and, in get_grasp_pose (click_alarmclock), ranks candidate poses by plan_batch: every candidate 'succeeds', so
    the first is taken. That pose only feeds an Action that replay executes from the stored path, so the replayed
    states are unchanged. Any other use fails loudly."""

    def __init__(self, *args, **kwargs):
        pass

    def plan_grippers(self, now_val, target_val):
        import numpy as np
        return dict(num_step=200, per_step=(target_val-now_val)/200, result=np.linspace(now_val, target_val, 200))

    def plan_batch(self, now_qpos, target_lst, *args, **kwargs):
        import numpy as np
        return dict(status=['Success']*len(target_lst), position=[np.asarray([now_qpos])]*len(target_lst))

    def __getattr__(self, name):
        raise RuntimeError(f'replay build used the motion planner ({name})')


@contextlib.contextmanager
def replay_planner():
    import envs.robot.robot as robot_module
    original = robot_module.CuroboPlanner
    robot_module.CuroboPlanner = ReplayPlanner
    try:
        yield
    finally:
        robot_module.CuroboPlanner = original


def worker(args):
    import numpy as np
    sys.path.insert(0, str(eae_launch.FORE/'v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'))
    from run_native import load_runtime
    _, _, official = load_runtime(f'EAE-steps-{args.task}')
    taskargs, _ = official.load_task_args(dict(task_name=args.task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
    # as collect_data.py's collection phase (save_data True there: we count frames in the patched _take_picture)
    taskargs.update(render_freq=0, save_data=False, need_plan=False, eval_mode=False, eval_video_log=False)
    seeds = [int(s) for s in (TRAJ/args.task/'seed.txt').read_text().split()]
    episodes, qpos = [], {}
    for i in range(args.shard, args.episodes, args.num_shards):
        traj = pickle.loads((TRAJ/args.task/'_traj_data'/f'episode{i}.pkl').read_bytes())
        env = official.class_decorator(args.task)
        frames, steps = [], []
        try:
            with replay_planner():
                env.setup_demo(now_ep_num=i, seed=seeds[i], **dict(copy.deepcopy(taskargs), left_joint_path=traj['left_joint_path'],
                                                                  right_joint_path=traj['right_joint_path']))
            env.set_path_lst(dict(taskargs, left_joint_path=traj['left_joint_path'], right_joint_path=traj['right_joint_path']))
            initial = actors(env)
            instrument(env, frames, steps)
            info = env.play_once()
            episodes.append(dict(episode=i, seed=seeds[i], frames=len(frames), success=bool(env.plan_success and env.check_success()),
                                 left_paths_used=int(env.left_cnt), right_paths_used=int(env.right_cnt),
                                 left_paths=len(traj['left_joint_path']), right_paths=len(traj['right_joint_path']),
                                 actors=initial, steps=steps, info=json.loads(json.dumps(info.get('info', {}), default=str))))
            qpos[f'episode{i}'] = np.stack(frames) if frames else np.zeros((0, 14), np.float32)
        finally:
            official.safe_close_env(env, clear_cache=True)
        print(json.dumps(dict(task=args.task, episode=i, frames=len(frames), steps=len(steps), success=episodes[-1]['success'])), flush=True)
    part = args.out/'shards'/f'{args.task}.{args.shard}'
    np.savez_compressed(part.with_name(part.name+'_qpos.npz'), **qpos)
    eae_launch.atomic(part.with_name(part.name+'.json'), dict(task=args.task, source=str(TRAJ/args.task), episodes=episodes))


def merge(out, task, num_shards):
    import numpy as np
    parts = [out/'shards'/f'{task}.{s}' for s in range(num_shards)]
    episodes = sorted((e for p in parts for e in json.loads(p.with_name(p.name+'.json').read_text())['episodes']), key=lambda e: e['episode'])
    qpos = {k: v for p in parts for k, v in np.load(p.with_name(p.name+'_qpos.npz')).items()}
    np.savez_compressed(out/f'{task}_qpos.npz', **qpos)
    eae_launch.atomic(out/f'{task}.json', dict(task=task, source=str(TRAJ/task), episodes=episodes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', help='comma list or @file (launcher)')
    parser.add_argument('--task', help='single task (worker)')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=6, help='sim processes per task (a replay is CPU-bound, ~6 min)')
    parser.add_argument('--gpus', default='0', help='shards round-robin over these GPUs')
    parser.add_argument('--parallel', type=int, default=0, help='at most this many shard processes at once (0: all)')
    parser.add_argument('--skip', default='', help='comma list of task.shard still running under another launcher')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.task:
        return worker(args)
    tasks = Path(args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
    (args.out/'logs').mkdir(parents=True, exist_ok=True); (args.out/'shards').mkdir(exist_ok=True)
    gpus, skip, base = eae_launch.int_list(args.gpus), set(filter(None, args.skip.split(','))), eae_launch.clean_environment()
    children, jobs = {}, []
    for t, task in enumerate(tasks):
        for shard in range(args.num_shards):
            if (args.out/f'{task}.json').exists() or (args.out/'shards'/f'{task}.{shard}.json').exists(): continue
            if f'{task}.{shard}' not in skip: jobs.append((t, task, shard))
    for t, task, shard in jobs:
        while args.parallel and sum(c.poll() is None for c in children.values()) >= args.parallel:
            time.sleep(15)
        env = eae_launch.sim_environment(base, gpus[(t*args.num_shards+shard) % len(gpus)])
        cache = Path('/tmp/eae_eval_cache/steps')/f'{task}.{shard}'; cache.mkdir(parents=True, exist_ok=True)
        with (args.out/'logs'/f'{task}.{shard}.log').open('a') as log:
            children[task, shard] = subprocess.Popen(
                [str(eae_launch.SIM), '-B', '-u', __file__, '--task', task, '--episodes', str(args.episodes), '--shard', str(shard),
                 '--num-shards', str(args.num_shards), '--out', str(args.out)],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                env=dict(env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache)))
    while any(c.poll() is None for c in children.values()):
        time.sleep(15)
    codes = {f'{t}.{s}': c.returncode for (t, s), c in children.items()}
    print(json.dumps(codes))
    for task in tasks:
        if not (args.out/f'{task}.json').exists() and all((args.out/'shards'/f'{task}.{s}.json').exists() for s in range(args.num_shards)):
            merge(args.out, task, args.num_shards)


if __name__ == '__main__':
    main()
