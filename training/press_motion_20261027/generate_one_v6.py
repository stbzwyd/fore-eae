"""One private raise/press pair, with the unchanged measured motion validator.

Each invocation owns GPU0's public flock until its simulator process exits.
The coordinator launches a fresh process for each pair so CUDA is released.
"""
import argparse
import fcntl
import json
import inspect
import textwrap
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'eval'))
import cf_motion_expert_push_v2 as core

_recipe, _branch_call = core.recipe, core.branch_call


def recipe(candidate):
    true, alternative = candidate['true']['frames'], candidate['alternative']['frames']
    if (len(true) == len(alternative) == 1 and
            (true[0]['verb'], alternative[0]['verb']) == ('raise', 'press') and
            true[0].get('arm') == alternative[0].get('arm') in core.SIDES and
            true[0].get('obj') == alternative[0].get('obj') and true[0].get('obj')):
        return dict(status='candidate', operation='raise_press_v1', arm=true[0]['arm'],
                    object=true[0]['obj'], simulation='UNVERIFIED',
                    semantics='Preserve original raise; close away from target, then world-axis descent toward target, measured new identity contact required')
    return _recipe(candidate)


def branch_call(operation, name, calls, start, side, obj):
    if operation != 'raise_press_v1':
        primitive, kwargs, pre, delta = _branch_call(operation, name, calls, start, side, obj)
        if operation == 'signed_vertical':
            # Official click tasks press the configured button/contact point,
            # not the mesh's arbitrary root pose (which may be at table height).
            point = start.get('official_contact_points_0', {}).get(obj)
            pre['official_contact_point_present'] = point is not None
            pre['near_target'] = point is not None and core.norm(core.difference(start['ee'][core.SIDES.index(side)][:3], point[:3])) <= .30
        return primitive, kwargs, pre, delta
    if len(calls) != 1:
        raise ValueError('Expected one original raise primitive')
    primitive, kwargs = calls[0]
    kwargs = dict(kwargs)
    if primitive != 'move_by_displacement' or float(kwargs.get('z', 0)) <= 0:
        raise ValueError('Expected positive original raise displacement')
    index = core.SIDES.index(side)
    ee, target = start['ee'][index], start['objects'][obj]
    pre = dict(near_target=core.norm(core.difference(ee[:3], target[:3])) <= .30,
               gripper_initially_open=not start['closed'][index],
               start_without_target_contact=not start['target_contact'][side][obj])
    if name == 'true':
        # Actual world-z motion is checked independently; arm-axis retreat may fail.
        return primitive, kwargs, pre, abs(float(kwargs['z']))
    # The EEF has a task/robot-specific offset from finger contact. This is only
    # a generation trajectory, never a success criterion or a changed anchor.
    descent = min(.12, max(.03, float(ee[2] - target[2]) - .075))
    return 'move_by_displacement', dict(arm_tag=side, x=0., y=0., z=-descent,
                                      move_axis='world'), pre, descent


core.recipe, core.branch_call = recipe, branch_call


def press_backend_class():
    # NEW subclass differs at exactly one explicit action sequence. Preserve all
    # replay, trace, contact and state-validation logic from the pinned backend.
    source = textwrap.dedent(inspect.getsource(core.RobotwinBackend.run_branch))
    original = "env.need_plan=True;env.move(originals[primitive](**kwargs))"
    replacement = """env.need_plan=True
        if prepared['recipe']['operation']=='raise_press_v1' and name=='alternative':
            # Official click_bell also closes away from its static target before
            # descending. The closure is recorded, and cannot itself pass press:
            # unchanged world displacement + new target contact + approach must all pass.
            env.move(originals['close_gripper'](arm_tag=prepared['recipe']['arm'],pos=0.))
        env.move(originals[primitive](**kwargs))"""
    assert source.count(original) == 1, 'Pinned backend call site changed'
    namespace = dict(core.__dict__)
    exec(compile(source.replace(original, replacement), __file__ + ':PressBackend', 'exec'), namespace)
    def capture(self, env, objects):
        state = core.RobotwinBackend.capture(self, env, objects)
        state['official_contact_points_0'] = {}
        state['press_reference_geometry'] = {}
        for obj in objects:
            actor = getattr(env, obj)
            try:
                point = actor.get_contact_point(0)
            except (AttributeError, KeyError, TypeError, IndexError):
                point = None
            if point is None:
                continue
            point = [float(x) for x in point]
            state['official_contact_points_0'][obj] = point
            state['press_reference_geometry'][obj] = {side: dict(
                actor_root_distance_m=core.norm(core.difference(state['ee'][i][:3], state['objects'][obj][:3])),
                official_contact_point0_distance_m=core.norm(core.difference(state['ee'][i][:3], point[:3])))
                for i, side in enumerate(core.SIDES)}
        return state
    return type('PressBackend', (core.RobotwinBackend,), dict(run_branch=namespace['run_branch'], capture=capture))


def higher_priority_pending():
    folder = ROOT / 'validation/exploration_eval_20261027'
    if not (folder / 'manifest.json').exists():
        return None
    manifest = core.read(folder / 'manifest.json')
    heartbeat = core.read(folder / 'heartbeat.json') if (folder / 'heartbeat.json').exists() else {}
    for job in manifest.get('jobs', []):
        # Parent authorizes a short private pair when only E5 is pending.
        # A pending name is not a GPU reservation; actual public locks take precedence.
        # The main E1-E4 locally runnable queue still wins before every pair.
        if job['name'].startswith('explore_e5_cfg_'):
            continue
        statepath = folder / 'state' / (job['name'] + '.json')
        state = core.read(statepath) if statepath.exists() else {}
        if state.get('status') in ('starting', 'running', 'external_running', 'complete', 'failed', 'blocked'):
            continue
        error = str(heartbeat.get('errors', {}).get(job['name'], '')) + str(state.get('error', ''))
        if 'WAIT_CHECKPOINT' in error:
            continue
        cp = Path(job['checkpoint'])
        if (all((cp / 'params' / name).is_file() for name in ('_METADATA', 'manifest.ocdbt')) and
                any((cp / 'assets').rglob('norm_stats.json'))):
            return job['name']
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--pair-id', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    prepared = core.load_plan(args.plan, pair_id=args.pair_id)[0]
    if not args.execute:
        print(json.dumps(dict(status='PLAN', pair_id=args.pair_id, recipe=prepared['recipe'])))
        return 0
    if os.uname().nodename != 'dsw-256313-7c5577578f-l44qk':
        raise RuntimeError('This finite press generator is authorized only on H204 GPU0')
    lockpath = ROOT / 'validation/recovery_20261026/gpu0.lock'
    with lockpath.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status='WAIT_RESOURCE', reason='GPU0 public lock held')), flush=True)
            return 75
        blocked = higher_priority_pending()
        compute = subprocess.check_output(['nvidia-smi', '--id=0', '--query-compute-apps=pid', '--format=csv,noheader'], text=True, timeout=15).strip()
        memory = int(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True, timeout=15).strip())
        if blocked or compute or memory > 512:
            print(json.dumps(dict(status='WAIT_RESOURCE', higher_priority=blocked, compute=compute, memory_mib=memory)), flush=True)
            return 75
        import h20_launch  # H20 ICD override before loading SAPIEN.
        import eae_launch
        os.environ.update(eae_launch.sim_environment(eae_launch.clean_environment(), 0))
        os.environ.update(OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
        # This process is already running: PYTHONPATH alone cannot update imports.
        sys.path.extend(p for p in os.environ['PYTHONPATH'].split(os.pathsep) if p not in sys.path)
        args.out.mkdir(parents=True, exist_ok=False)
        core.publish(args.out / 'STARTED.json', dict(pid=os.getpid(), utc=core.now(), pair_id=args.pair_id,
                     gpu=0, public_lock=str(lockpath), source_sha256=core.sha(__file__), priority='below runnable E2-E4'))
        backend = press_backend_class()(args.out / 'logs')
        backend._runtime_provenance.update(near_target_reference='official Actor.get_contact_point(0); threshold remains 0.30m', press_wrapper=str(Path(__file__).resolve()), press_wrapper_sha256=core.sha(__file__))
        receipt = core.collect_pair(prepared, backend, args.out / args.pair_id)
        print(json.dumps(dict(status='MEASURED', pair_id=args.pair_id, pair_valid=receipt['pair_valid'],
                             receipt=str(args.out / args.pair_id / 'pair_result.json'))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
