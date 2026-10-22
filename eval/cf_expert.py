"""Stage 3 feasibility: counterfactual expert demonstrations of single steps (data only, no training).

B0 does not follow arm swaps (E0 arm_follow 0.08, E5 oracle@16 0.03): RoboTwin experts pick the arm from the
object's x position, so the training data never shows the other arm doing a step. Here the RoboTwin expert itself
executes counterfactual step captions (step_captions counterfactuals of kind arm/object):

  1. expert plan of the scene (need_plan=True, instrumented as step_eval.py; cached in expert.pkl), giving the steps
     and their captions (step_captions.Episode(...).steps(), one step per move);
  2. per step k and variant (the true step, or one counterfactual caption): rebuild, replay the stored expert paths
     to the start of step k, switch to live cuRobo planning (need_plan=True) and call step k's primitives with the
     counterfactual's arguments, execute that one move, stop. Frames of move k are recorded as collect_data.py does
     (qpos every frame, the three cameras every --stride-th frame; action[t] = qpos[t+1]).

Substitutions (the frame the counterfactual rewrote -> the primitive that built it):
  arm    : arm_tag -> the other arm (single-primitive steps, as step_captions only makes arm counterfactuals there)
  object : grasp_actor's actor -> the other object (grasp / hover)
  target : place_actor's target_pose moved to the other target with the demo's offset from its target, rotated (in
           45 degree steps, first fit) until every other object is CLEAR m farther than the new target
Counterfactuals whose precondition the step's start state lacks are labelled without simulation: a held-object verb
(lift, place, ...) for an arm that does not hold the object, a press by an arm that did not move to the object.
Everything else (raw Action steps, unnamed objects, other verbs) is 'unsupported'.

Outcome of an executed variant: plan_failed (cuRobo failed, or grasp_actor found no grasp pose: can_follow=false),
or the semantic check of the counterfactual frame after the move: grasp = the arm's gripper links touch the object;
hover = the arm's end effector moved MOVED m, came closer to the object and ended within HOVER m of it, nearer
to it than to any other object; place / move_onto = the object's nearest other object (xy) is the
target, within ON_TOL (on/in) or NEAR (next_to); a place without target object ends on the table side the frame
names; other verbs are 'unchecked'. The 'true' variant runs the same pipeline on the demo step (pipeline check:
should mostly succeed).

cuRobo planners depend only on the embodiment, so one pair is built per process and reused by every env build
(RoboTwin itself reuses them across resets; robot.py keeps a planner that isinstance-matches CuroboPlanner).

  python cf_expert.py --name s3_cf_smoke --tasks @dev_8.txt --episodes 0 --gpus 4 --num-shards 1
Writes results/<name>/<task>/episodeNNN/{expert.pkl, rows.json, result.json, step{k}_{variant}.npz}, summary.json.
"""
import argparse
import contextlib
import copy
import gc
import inspect
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np

import eae_launch
import eae_run
import step_annotate
import step_captions

HERE = Path(__file__).resolve().parent
EXPERT_ATTEMPTS = 3
KINDS = ('arm', 'object')
HELD_VERBS = {'lift', 'lower', 'place', 'move_onto', 'carry', 'release', 'slide', 'push', 'pull', 'shake', 'rotate', 'pour',
              'pick_from'}
# get_arm_pose is ~0.25 m from a hovered object (click_bell); a held hammer's center ends 0.064 m from the block it is on
HOVER, MOVED, ON_TOL, CLEAR = 0.3, 0.05, 0.1, 0.05


def cache_planners():
    import envs.robot.robot as robot_module
    base = robot_module.CuroboPlanner

    class CachedPlanner(base):
        made = {}

        def __new__(cls, origin, joints, all_joints, yml_path=None):
            key = (yml_path, tuple(np.round(origin.p, 6)), tuple(np.round(origin.q, 6)), tuple(joints), tuple(all_joints))
            if key not in cls.made:
                cls.made[key] = super().__new__(cls)
            return cls.made[key]

        def __init__(self, *args, **kwargs):
            if not getattr(self, '_ready', False):
                super().__init__(*args, **kwargs)
                self._ready = True

    robot_module.CuroboPlanner = CachedPlanner


def position(env, name):
    return np.asarray(getattr(env, name).get_pose().p, float)


def gripper_contact(env, arm, obj):
    links = {g[0].child_link.get_name() for g in getattr(env.robot, f'{arm}_gripper')}
    name = getattr(env, obj).get_name()
    for contact in env.scene.get_contacts():
        a, b = contact.bodies[0].entity.name, contact.bodies[1].entity.name
        other = b if a == name else a if b == name else None
        if other in links and len(contact.points): return True
    return False


def hovered(ee, ee_start, obj, positions):
    """(verdict, details): the end effector moved MOVED m, came closer to obj and ended within HOVER m of it, nearer to it
    than to any other object (an idle arm at home can be within HOVER of an object at the table's edge)."""
    dist = {o: float(np.linalg.norm(np.subtract(p, ee))) for o, p in positions.items()}
    approach = float(np.linalg.norm(np.subtract(positions[obj], ee_start))) - dist[obj]
    moved = float(np.linalg.norm(np.subtract(ee, ee_start)))
    return dist[obj] < HOVER and min(dist, key=dist.get) == obj and approach > 0 and moved > MOVED, \
        dict(ee_dist=dist, approach=approach, moved=moved)


def outcome(env, f, objects, start):
    """Does the scene after the move satisfy frame f? (verdict, details)"""
    arm, obj = f['arm'], f.get('obj')
    if f['verb'] == 'grasp':
        return gripper_contact(env, arm, obj), {}
    if f['verb'] == 'hover':
        return hovered(np.asarray(env.get_arm_pose(arm), float)[:3], start[f'{arm}_ee'], obj,
                       {o: position(env, o) for o in objects})
    if f['verb'] in ('place', 'move_onto'):
        here = position(env, obj)
        if f['target'] is None:  # 'place the block in the middle of the table'
            return step_captions.place_name(here) == f['where'], dict(xyz=here.tolist())
        dist = {o: float(np.linalg.norm(position(env, o)[:2]-here[:2])) for o in objects if o != obj}
        nearest = min(dist, key=dist.get)
        limit = step_captions.NEAR if f['relation'] == 'next_to' else \
            step_captions.RECEPTACLE['in'] if f['relation'] == 'in' else ON_TOL
        return nearest == f['target'] and dist[nearest] < limit, dict(xy_dist=dist)
    raise ValueError(f['verb'])


def held_before(steps, k):
    """Object each arm holds / last approached when step k starts, from the frames of steps 0..k-1."""
    held, last = {'left': None, 'right': None}, {'left': None, 'right': None}
    for step in steps[:k]:
        for f in step['frames']:
            if f['verb'] == 'grasp': held[f['arm']] = f['obj']
            if f['verb'] in ('place', 'release', 'open'): held[f['arm']] = None
            if f.get('obj') is not None: last[f['arm']] = f['obj']
    return held, last


def plan_variant(step, prims, frames, held, last, objects):
    """('execute', substitution) | (label, reason) for a variant with these frames of step `step`."""
    if not prims: return 'unsupported', 'raw Action step'
    changed = [i for i, (a, b) in enumerate(zip(step['frames'], frames)) if a != b]
    if not changed: return 'execute', {}
    i = changed[0]
    f, keys = frames[i], {k for k in frames[i] if frames[i].get(k) != step['frames'][i].get(k)}
    if len(prims) != len(step['frames']) or any(p['arm'] != g['arm'] for p, g in zip(prims, step['frames'])):
        return 'unsupported', 'step is not one frame per primitive'
    if any(str(f.get(key) or '').startswith('#') for key in ('obj', 'target')):
        return 'unsupported', 'unnamed object'
    if f['verb'] in HELD_VERBS and held[f['arm']] != f['obj']:
        return 'precondition', f"the {f['arm']} arm does not hold {f['obj']}"
    if f['verb'] == 'press' and last[f['arm']] != f['obj']:
        return 'precondition', f"the {f['arm']} arm is not at {f['obj']}"
    p = prims[i]
    if keys == {'arm'} and len(prims) == 1:
        return 'execute', dict(arm=True)
    if keys == {'obj'} and p['primitive'] == 'grasp_actor' and f['verb'] in ('grasp', 'hover') and f['obj'] in objects:
        return 'execute', dict(index=i, obj=f['obj'])
    if keys <= {'target', 'relation'} and p['primitive'] == 'place_actor' and f['target'] in objects:
        return 'execute', dict(index=i, target=f['target'], demo_target=step['frames'][i]['target'], obj_held=f['obj'],
                               relation=f['relation'])
    return 'unsupported', f"{p['primitive']} / {f['verb']} / {sorted(keys)}"


def bind(env, name, args, kwargs):
    """A primitive's call as keyword arguments (its own signature)."""
    signature = inspect.signature(getattr(type(env), name))
    bound = signature.bind(env, *args, **kwargs)
    call = {}
    for key, value in list(bound.arguments.items())[1:]:
        if signature.parameters[key].kind == inspect.Parameter.VAR_KEYWORD: call.update(value)
        else: call[key] = value
    return call


def retarget(env, pose, sub, objects):
    """The demo place pose moved to sub['target'] (see the module docstring); (pose, rotation in degrees or None)."""
    here, there = position(env, sub['demo_target']), position(env, sub['target'])
    p = np.asarray(step_annotate.position(pose))
    offset, others = p[:2]-here[:2], [o for o in objects if o not in (sub['obj_held'], sub['target'])]
    for degrees in (0, 45, -45, 90, -90, 135, -135, 180):
        c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        xy = there[:2] + np.array([c*offset[0]-s*offset[1], s*offset[0]+c*offset[1]])
        if all(np.linalg.norm(xy-position(env, o)[:2]) > np.linalg.norm(offset)+CLEAR for o in others): break
    else:
        degrees, xy = None, there[:2]+offset
    delta = np.r_[xy-p[:2], 0.0 if sub['relation'] == 'next_to' else there[2]-here[2]]
    return translated(pose, delta), degrees


def translated(pose, delta):
    import sapien
    if isinstance(pose, sapien.Pose): return sapien.Pose(np.asarray(pose.p)+delta, pose.q)
    a = np.array(pose, dtype=float)
    if a.shape == (4, 4): a[:3, 3] += delta
    else: a[:3] += delta
    return a if isinstance(pose, np.ndarray) else a.tolist()


def run_variant(env, k, sub, stride, objects):
    """Replay (need_plan=False) to step k, run step k live with the substitution, stop after its move.
    Returns (record of move k, error message or None)."""
    steps, qpos, shots = [], [], {}
    step_annotate.instrument(env, qpos, steps)
    state = dict(index=0, live=False, start=None, recording=False, after=None, rotation=None)
    count, logged_move = env._take_picture, env.move

    def take_picture():
        if state['recording'] and (len(qpos) - state['first']) % stride == 0:
            obs = env.get_obs()
            shots[len(qpos)] = [np.asarray(obs['observation'][c]['rgb'], np.uint8) for c in eae_run.CAMERAS]
        count()

    def wrap(name, logged):
        def primitive(*args, **kwargs):
            if len(steps) != k or state['depth']:
                return logged(*args, **kwargs)
            if not state['live']:
                state.update(live=True, start=step_annotate.robot_state(env), start_objects={o: position(env, o).tolist() for o in objects})
                env.need_plan = True
            call = bind(env, name, args, kwargs)
            i = state['index']; state['index'] += 1
            if sub.get('arm'):
                call['arm_tag'] = call['arm_tag'].opposite if hasattr(call['arm_tag'], 'opposite') else step_captions.OTHER[call['arm_tag']]
            if sub.get('index') == i and 'obj' in sub:
                call['actor'] = getattr(env, sub['obj'])
            if sub.get('index') == i and 'target' in sub:
                call['target_pose'], state['rotation'] = retarget(env, call['target_pose'], sub, objects)
            state['depth'] += 1
            try: return logged(**call)
            finally: state['depth'] -= 1
        return primitive

    state['depth'] = 0
    for name in step_annotate.PRIMITIVES:
        setattr(env, name, wrap(name, getattr(env, name)))

    def move(*args, **kwargs):
        if len(steps) != k:
            return logged_move(*args, **kwargs)
        if not state['live']:
            raise RuntimeError(f'step {k} has no primitive call')
        state.update(recording=True, first=len(qpos))
        try: result = logged_move(*args, **kwargs)
        finally: state['recording'] = False
        state['after'] = result
        raise step_annotate.StopReplay(k)

    env.move = move
    env._take_picture = take_picture
    try:
        env.play_once()
        return None, f'replay finished before step {k}'
    except step_annotate.StopReplay:
        pass
    entry = steps[k]
    keys = sorted(shots)
    first = state['first']
    return dict(entry=entry, start=state['start'], start_objects=state['start_objects'], rotation=state['rotation'],
                qpos=np.stack(qpos[first:]).astype(np.float32) if len(qpos) > first else np.zeros((0, 14), np.float32),
                shot_frames=np.asarray(keys, np.int64)-first,
                images={n: np.stack([shots[s][c] for s in keys]) if keys else np.zeros((0,), np.uint8)
                        for c, n in enumerate(('head', 'left', 'right'))}), None


def save_npz(path, **arrays):
    partial = path.with_name(path.name+'.partial.npz')
    np.savez_compressed(partial, **arrays)
    partial.replace(path)


def worker(args):
    sys.path.insert(0, str(eae_run.OFFICIAL))
    from run_native import load_runtime
    _, _, official = load_runtime(f'EAE-cfexpert-{args.name}-{args.shard}')
    cache_planners()
    out_root = args.out
    status = out_root/f'worker{args.shard}.json'
    for index, scene in enumerate(eae_run.scenes(args.tasks, args.episodes, args.panel)):
        if index % args.num_shards != args.shard: continue
        task, episode = scene['task'], scene['episode']
        out = out_root/task/f'episode{episode:03d}'
        if (out/'result.json').exists(): continue
        out.mkdir(parents=True, exist_ok=True)
        taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
        taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)  # as build_panels.py
        started = time.monotonic()

        def build(**extra):
            env = official.class_decorator(task)
            env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **dict(copy.deepcopy(taskargs), **extra))
            return env

        try:
            cache = out/'expert.pkl'
            if cache.exists():
                initial, log, paths, expert_s = pickle.loads(cache.read_bytes())
            else:
                t0 = time.monotonic()
                for attempt in range(EXPERT_ATTEMPTS):
                    env = build(need_plan=True)
                    try:
                        initial = step_annotate.actors(env); log = []
                        step_annotate.instrument(env, [], log)
                        env.play_once()
                        expert_ok = bool(env.plan_success and env.check_success())
                        paths = dict(left_joint_path=copy.deepcopy(env.left_joint_path), right_joint_path=copy.deepcopy(env.right_joint_path))
                    finally:
                        official.safe_close_env(env, clear_cache=True)
                        del env; gc.collect()
                    if expert_ok: break
                expert_s = time.monotonic()-t0
                if not expert_ok:
                    eae_run.atomic(out/'result.json', dict(scene, skipped=f'expert failed {EXPERT_ATTEMPTS} plans', rows=[], complete=True))
                    continue
                cache.with_suffix('.tmp').write_bytes(pickle.dumps((initial, log, paths, expert_s)))
                cache.with_suffix('.tmp').replace(cache)
            steps = step_captions.Episode(task, dict(actors=initial, steps=log)).steps()
            objects = [o for o in initial if o not in step_captions.SCENERY]
            rows = json.loads((out/'rows.json').read_text()) if (out/'rows.json').exists() else []
            finished = {(r['step'], r['variant']) for r in rows}
            for k, step in enumerate(steps):
                held, last = held_before(steps, k)
                variants = [('true', 'true', step['caption'], step['frames'])]
                count = {}
                for cf in step['counterfactuals']:
                    if cf['kind'] in KINDS:
                        count[cf['kind']] = count.get(cf['kind'], -1)+1
                        variants.append((f"{cf['kind']}{count[cf['kind']]}", cf['kind'], cf['caption'], cf['frames']))
                for name, kind, caption, frames in variants:
                    if (k, name) in finished: continue
                    eae_run.atomic(status, dict(task=task, episode=episode, step=k, variant=name, time=time.time()))
                    label, sub = plan_variant(step, log[k]['primitives'], frames, held, last, objects)
                    row = dict(step=k, variant=name, kind=kind, caption=caption, frames=frames, demo_caption=step['caption'],
                               demo_frames=step['frames'], expert_frames=step['end']-step['start'], label=label)
                    if label != 'execute':
                        row.update(reason=sub)
                    else:
                        row['substitution'] = sub
                        t0 = time.monotonic()
                        stored = copy.deepcopy(paths)  # live planning of step k appends to the env's path lists
                        env = build(need_plan=False, **stored)
                        try:
                            env.set_path_lst(dict(taskargs, need_plan=False, **stored))
                            try:
                                record, error = run_variant(env, k, sub, args.stride, objects)
                            except AssertionError as e:  # grasp_actor found no grasp pose for this arm / object
                                if 'target_pose cannot be None' not in str(e): raise
                                record, error = None, None
                                row.update(result='plan_failed', reason='no grasp pose', plan_success=False)
                            except Exception:
                                record, error = None, traceback.format_exc()
                            if record is not None:
                                ok = bool(env.plan_success and record['entry']['plan_success'])
                                checks = [outcome(env, g, objects, record['start']) for g in frames if g['verb'] in ('grasp', 'hover', 'place', 'move_onto')]
                                drift = 0.0 if k == 0 else max(float(np.linalg.norm(np.subtract(record['start'][f'{a}_ee'], log[k-1]['robot_after'][f'{a}_ee'])))
                                                               for a in ('left', 'right'))
                                row.update(plan_success=ok, frames_recorded=len(record['qpos']), shots=len(record['shot_frames']),
                                           follow=bool(ok and checks and all(c[0] for c in checks)) if checks else None,
                                           checks=[c[1] for c in checks], replay_drift=drift, target_rotation=record['rotation'],
                                           primitives=record['entry']['primitives'], start=record['start'], start_objects=record['start_objects'],
                                           end=step_annotate.robot_state(env), end_objects={o: position(env, o).tolist() for o in objects})
                                row['result'] = 'plan_failed' if not ok else 'unchecked' if row['follow'] is None else \
                                    'followed' if row['follow'] else 'not_followed'
                                if len(record['qpos']):
                                    save_npz(out/f'step{k}_{name}.npz', qpos=record['qpos'], shot_frames=record['shot_frames'], **record['images'])
                            elif error is not None:
                                row.update(result='error', error=error)
                        finally:
                            official.safe_close_env(env, clear_cache=True)
                            del env; gc.collect()
                        row['elapsed_s'] = time.monotonic()-t0
                    rows.append(row)
                    eae_run.atomic(out/'rows.json', rows)
                    print(json.dumps(dict(task=task, episode=episode, step=k, variant=name, caption=caption, label=label,
                                          result=row.get('result'), reason=row.get('reason'))), flush=True)
            eae_run.atomic(out/'result.json', dict(scene, objects=objects, steps=steps, rows=rows, expert_s=expert_s,
                                                   complete=True, elapsed_s=time.monotonic()-started))
        except BaseException:
            eae_run.atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
            raise
    eae_run.atomic(status, dict(phase='complete', time=time.time()))


def summarize(out):
    rows = [dict(r, task=p.parent.parent.name) for p in sorted(out.glob('*/episode*/result.json'))
            for r in json.loads(p.read_text()).get('rows', [])]
    table = {}
    for r in rows:
        key = f"{r['task']}/{r['kind']}"
        cell = table.setdefault(key, {})
        tag = r['label'] if r['label'] != 'execute' else r.get('result', 'error')
        cell[tag] = cell.get(tag, 0)+1
    return dict(rows=len(rows), by_task_kind=table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--tasks', required=True, help='comma list or @file')
    parser.add_argument('--episodes', default='0-4')
    parser.add_argument('--panel', type=Path, default=HERE/'scene_panels/train_s200000')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--shard', type=int, default=None, help='worker')
    args = parser.parse_args()
    # load_runtime changes the working directory to the RoboTwin checkout.
    args.out, args.panel = (HERE/'results'/args.name).resolve(), args.panel.resolve()
    args.tasks = Path(args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
    args.episodes = eae_launch.int_list(args.episodes)
    if args.shard is not None:
        return worker(args)
    (args.out/'logs').mkdir(parents=True, exist_ok=True)
    gpus, base, children = eae_launch.int_list(args.gpus), eae_launch.clean_environment(), []
    for shard in range(args.num_shards):
        cache = Path('/tmp/eae_eval_cache/cfexpert')/f'{args.name}.{shard}'; cache.mkdir(parents=True, exist_ok=True)
        env = eae_launch.sim_environment(base, gpus[shard % len(gpus)])
        with (args.out/'logs'/f'worker{shard}.log').open('a') as log:
            children.append(subprocess.Popen(
                [str(eae_launch.SIM), '-B', '-u', __file__, '--name', args.name, '--tasks', ','.join(args.tasks),
                 '--episodes', ','.join(map(str, args.episodes)), '--panel', str(args.panel), '--stride', str(args.stride),
                 '--num-shards', str(args.num_shards), '--shard', str(shard)],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                env=dict(env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache))))
    codes = [c.wait() for c in children]
    eae_run.atomic(args.out/'summary.json', dict(codes=codes, **summarize(args.out)))
    print(json.dumps(dict(codes=codes)))


if __name__ == '__main__':
    main()
