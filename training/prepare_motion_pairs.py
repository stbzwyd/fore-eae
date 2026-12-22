"""CPU-only motion-pair plans and evidence validation; never launches a simulator.

Plan inputs are existing PRIVATE cf_expert result.json files and training panels.
An unexecuted candidate is never a positive. Validation creates a separate report,
preserves failed attempts, and does not modify a dataset, loader, or queue.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'motion_pair_plan_v2_push'
LEGACY_PROTOCOL = 'motion_pair_plan_v1'
EXECUTION = 'cf_motion_expert_v1'
SPLITS = {'train': [0, 19], 'validation': [20, 24], 'test': [25, 29], 'reserve': [30, 39]}
LEGACY_THRESHOLDS = {'same_start_atol': 1e-6, 'actual_motion_m': .005, 'vertical_motion_m': .01,
                     'press_raise_min_m': .03, 'press_raise_fraction': .7}
THRESHOLDS = dict(LEGACY_THRESHOLDS, push_min_xy_m=.03, push_max_lift_m=.025,
                 push_min_open_command=.95, push_contact_motion_min_m=.01)
SUPPORTED_VERBS = {'press', 'raise', 'lift', 'lower', 'hover', 'grasp', 'release', 'close', 'push'}


class Contract(ValueError):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise Contract(message)


def private_path(path):
    path = Path(path).resolve()
    require(not any('official' in p.lower() or 'ck_heldout' in p.lower() for p in path.parts),
            'Official/heldout evaluation source is forbidden: ' + str(path))
    return path


def split_for(episode):
    for name, (lo, hi) in SPLITS.items():
        if lo <= episode <= hi:
            return name
    return 'excluded'


def frame_pair(candidate):
    a, b = candidate['true']['frames'], candidate['alternative']['frames']
    require(len(a) == len(b) == 1, 'Only single-frame motion edits are registered')
    a, b = a[0], b[0]
    require(a.get('arm') in ('left', 'right') and a.get('arm') == b.get('arm'), 'Motion edit changed arm')
    require(a.get('verb') != b.get('verb'), 'Motion edit did not change verb')
    require(a.get('verb') in SUPPORTED_VERBS and b.get('verb') in SUPPORTED_VERBS,
            'Motion pair lacks a registered semantic validator')
    # raise/close omit an object; every shared argument must still agree.
    for key in ('obj', 'target', 'relation', 'where'):
        if a.get(key) is not None and b.get(key) is not None:
            require(a[key] == b[key], 'Motion edit also changed ' + key)
    return a, b


def make_plan(sources, panel, episodes=None):
    panel = private_path(panel)
    seen, candidates, panels = set(), [], {}
    for source in sources:
        source = private_path(source)
        paths = [source] if source.is_file() else sorted(source.glob('*/episode*/result.json'))
        for path in paths:
            result = load(path)
            seed, episode, task = result.get('seed'), result.get('episode'), result.get('task')
            require(isinstance(seed, int) and seed >= 200000, 'Training seed must be >=200000: ' + str(path))
            require(isinstance(episode, int) and episode >= 0 and isinstance(task, str), 'Invalid scene identity')
            if episodes is not None and episode not in episodes:
                continue
            require((task, episode) not in seen, 'Duplicate scene metadata: ' + str((task, episode)))
            seen.add((task, episode))
            if task not in panels:
                pp = private_path(panel / (task + '.json'))
                panels[task] = pp, load(pp), digest(pp)
            pp, pv, ph = panels[task]
            accepted = pv.get('accepted', [])
            require(episode < len(accepted) and accepted[episode].get('seed') == seed,
                    'Result seed differs from accepted PRIVATE panel')
            cache = path.parent / 'expert.pkl'
            identity = dict(result_path=str(path.resolve()), result_sha256=digest(path),
                            expert_path=str(cache.resolve()), expert_sha256=digest(cache) if cache.is_file() else None,
                            panel_path=str(pp), panel_sha256=ph)
            for step, row in enumerate(result.get('steps', [])):
                for alt, cf in enumerate(row.get('counterfactuals', [])):
                    if cf.get('kind') != 'motion':
                        continue
                    key = dict(task=task, episode=episode, seed=seed, step=step, alternative_index=alt)
                    candidate = dict(key, pair_id='motion_' + hashlib.sha256(encoded(key)).hexdigest()[:24],
                        split=split_for(episode), source=identity,
                        true=dict(caption=row['caption'], frames=row['frames']),
                        alternative=dict(caption=cf['caption'], frames=cf['frames']),
                        motion_type='_'.join(f.get('verb', '?') for f in row['frames']) + '_to_' +
                                    '_'.join(f.get('verb', '?') for f in cf['frames']),
                        plan_status='candidate', reasons=[],
                        requirements=dict(independent_reset_replay=True, complete_initial_state=True,
                                          both_plan_and_semantic_success=True, full_frame_suffix=True,
                                          at_least_one_actual_motion=True, same_start_atol=THRESHOLDS['same_start_atol']))
                    try:
                        frame_pair(candidate)
                        require(identity['expert_sha256'] is not None, 'Missing source expert cache')
                        require(candidate['split'] != 'excluded', 'Episode outside registered splits')
                    except Contract as error:
                        candidate.update(plan_status='blocked', reasons=[str(error)])
                    candidates.append(candidate)
    require(candidates, 'No private motion candidates found')
    return dict(protocol=PROTOCOL, created_utc=now(), seed_floor=200000,
                split_definition=SPLITS, thresholds=THRESHOLDS,
                split_scope='Motion-pair split only; earlier base/CF training may already contain these scenes. '
                            'This is not a claim of model-wide unseen scenes.',
                positive_count=0, train_data_modified=False, candidates=candidates,
                summary=dict(scenes=len(seen), candidates=len(candidates),
                             status_counts=dict(collections.Counter(c['plan_status'] for c in candidates)),
                             split_counts=dict(collections.Counter(c['split'] for c in candidates)),
                             motion_counts=dict(collections.Counter(c['motion_type'] for c in candidates))))


def verify_plan(plan):
    require(plan.get('protocol') in (PROTOCOL, LEGACY_PROTOCOL), 'Wrong plan protocol')
    expected_thresholds = LEGACY_THRESHOLDS if plan['protocol'] == LEGACY_PROTOCOL else THRESHOLDS
    require(plan.get('split_definition') == SPLITS and plan.get('thresholds') == expected_thresholds,
            'Registered split/threshold contract differs')
    require(plan.get('positive_count') == 0 and plan.get('train_data_modified') is False, 'Plan must not label positives')
    ids, files, metadata = set(), {}, {}
    for candidate in plan['candidates']:
        require(candidate['pair_id'] not in ids, 'Duplicate pair_id')
        ids.add(candidate['pair_id'])
        require(candidate['seed'] >= 200000 and candidate['split'] == split_for(candidate['episode']), 'Seed/split mismatch')
        for prefix in ('result', 'panel', 'expert'):
            p, expected = candidate['source'][prefix + '_path'], candidate['source'][prefix + '_sha256']
            private_path(p)
            if expected is None:
                require(candidate['plan_status'] == 'blocked', 'Runnable candidate lacks cache SHA')
                continue
            if p not in files:
                files[p] = digest(p)
            require(files[p] == expected, 'Immutable source changed: ' + p)
        source = candidate['source']
        result = metadata.setdefault(source['result_path'], load(source['result_path']))
        panel = metadata.setdefault(source['panel_path'], load(source['panel_path']))
        require(all(result.get(k) == candidate[k] for k in ('task', 'episode', 'seed')), 'Plan scene identity differs from source')
        require(panel['accepted'][candidate['episode']]['seed'] == candidate['seed'], 'Plan differs from private panel')
        step = result['steps'][candidate['step']]
        require(candidate['true'] == {k: step[k] for k in ('caption', 'frames')}, 'Plan true action differs from source')
        alt = step['counterfactuals'][candidate['alternative_index']]
        require(alt['kind'] == 'motion' and candidate['alternative'] == {k: alt[k] for k in ('caption', 'frames')},
                'Plan alternative differs from source')


def numeric_tree(value):
    if isinstance(value, dict):
        return {k: numeric_tree(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [numeric_tree(v) for v in value]
    require(isinstance(value, (bool, int, float)) and math.isfinite(float(value)), 'Nonfinite/non-numeric state')
    return value


def close_tree(a, b, atol):
    require(type(a) is type(b), 'State tree types differ')
    if isinstance(a, dict):
        require(a.keys() == b.keys(), 'State entities differ')
        for k in a:
            close_tree(a[k], b[k], atol)
    elif isinstance(a, list):
        require(len(a) == len(b), 'State vector sizes differ')
        for x, y in zip(a, b):
            close_tree(x, y, atol)
    else:
        require(abs(float(a) - float(b)) <= atol, 'Independent replay initial state differs')


def vector(value, size, name):
    require(isinstance(value, list) and len(value) == size, name + ' has wrong dimension')
    require(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value),
            name + ' must be finite numeric')
    return value


def canonical_pose(value):
    value = list(vector(value, 7, 'pose'))
    q = value[3:]
    norm = math.sqrt(sum(x*x for x in q))
    require(abs(norm-1) < 1e-3, 'Pose quaternion is not normalized')
    sign = next((1 if x > 0 else -1 for x in q if abs(x) > 1e-12), 1)
    return value[:3] + [x/norm*sign for x in q]


def initial_state(branch):
    value = branch['initial_state']
    require(value.get('capture_complete') is True, 'Initial physical state capture is incomplete')
    control = value.get('control_qpos14', value.get('qpos'))
    if 'control_qpos14' not in value:
        require(value.get('qpos_semantics') == 'policy_control14', 'qpos14 must declare control/command semantics')
    vector(control, 14, 'control_qpos14')
    for key in ('physical_arm_qpos12', 'physical_arm_qvel12'):
        vector(value[key], 12, key)
    require(len(value['ee']) == 2, 'Both EE poses required')
    ee = [canonical_pose(pose) for pose in value['ee']]
    require(isinstance(value['objects'], dict) and value['objects'], 'Full object poses required')
    require(set(value['objects']) == set(value['object_velocities']), 'Missing object velocities')
    objects = {name: canonical_pose(pose) for name, pose in value['objects'].items()}
    for name in objects:
        for key in ('linear', 'angular'):
            vector(value['object_velocities'][name][key], 3, 'object velocity')
    for key in ('entity_qpos', 'entity_qvel'):
        require(isinstance(value[key], dict) and value[key], 'Actual complete articulation state required')
        require(set(value[key]) == set(value['entity_qpos']), 'Articulation state keys differ')
        for name, item in value[key].items():
            require(isinstance(item, list) and item, 'Empty actual articulation state')
            vector(item, len(item), key + '/' + name)
    require(len(value['closed']) == 2 and all(type(x) is bool for x in value['closed']), 'Both gripper states required')
    return numeric_tree(dict(control_qpos14=control, ee=ee, objects=objects, **{k: value[k] for k in
        ('physical_arm_qpos12', 'physical_arm_qvel12', 'object_velocities',
         'entity_qpos', 'entity_qvel', 'closed')}))


def artifact_path(branch, receipt_path):
    value = branch['artifact']
    path = Path(value['path'])
    if not path.is_absolute():
        path = receipt_path.parent / path
    require(path.is_file() and digest(path) == value['sha256'], 'Suffix artifact missing/SHA mismatch')
    return path.resolve()


def suffix_evidence(path, start, frame, branch, thresholds):
    import numpy as np  # CPU only; plan does not require NumPy.
    with np.load(path, allow_pickle=False) as z:
        required = {'qpos', 'physical_arm_qpos', 'physical_arm_qvel', 'ee', 'closed', 'object_names',
                    'object_poses', 'target_contact', 'shot_frames', 'head', 'left', 'right'}
        require(required <= set(z.files), 'Suffix is missing full-frame state/RGB fields')
        q, ee, closed, poses = (np.asarray(z[k]) for k in ('qpos', 'ee', 'closed', 'object_poses'))
        names = z['object_names'].tolist()
        n = len(q)
        require(n >= 2 and q.shape == (n, 14) and ee.shape == (n, 2, 7) and closed.shape == (n, 2), 'Invalid suffix dimensions')
        real_q, real_v = np.asarray(z['physical_arm_qpos']), np.asarray(z['physical_arm_qvel'])
        require(real_q.shape == real_v.shape == (n, 12) and np.isfinite(real_q).all() and np.isfinite(real_v).all(),
                'Incomplete/nonfinite physical arm suffix')
        require(len(names) == len(set(names)) and set(names) == set(start['objects']), 'Suffix object identities differ')
        require(poses.shape == (n, len(names), 7), 'Incomplete suffix object poses')
        contacts = np.asarray(z['target_contact'])
        require(contacts.shape == (n, 2, len(names)) and np.isin(contacts, [0, 1]).all(), 'Incomplete target-contact trace')
        require(all(np.isfinite(x).all() for x in (q, ee, closed, poses)), 'Nonfinite suffix')
        require(np.isin(closed, [0, 1]).all(), 'Invalid gripper state sequence')
        require(np.array_equal(z['shot_frames'], np.arange(n)), 'Strided/missing RGB frames')
        for key in ('head', 'left', 'right'):
            image = z[key]
            require(image.ndim == 4 and image.shape[0] == n and image.shape[-1] == 3 and image.dtype == np.uint8,
                    'Incomplete RGB suffix: ' + key)
        atol = thresholds['same_start_atol']
        require(np.allclose(real_q[0], start['physical_arm_qpos12'], atol=atol, rtol=0) and
                np.allclose(real_v[0], start['physical_arm_qvel12'], atol=atol, rtol=0), 'Suffix physical arm start mismatch')
        require(np.allclose(q[0], start['control_qpos14'], atol=atol, rtol=0), 'Suffix does not include control start')
        ee_start = np.asarray([canonical_pose(p.tolist()) for p in ee[0]])
        object_start = np.asarray([canonical_pose(p.tolist()) for p in poses[0]])
        require(np.allclose(ee_start, start['ee'], atol=atol, rtol=0) and np.array_equal(closed[0], start['closed']), 'Suffix EE/gripper start mismatch')
        expected = np.asarray([start['objects'][name] for name in names])
        require(np.allclose(object_start, expected, atol=atol, rtol=0), 'Suffix object start mismatch')
        arm = 0 if frame['arm'] == 'left' else 1
        movement = float(np.linalg.norm(ee[:, :, :3] - ee[0, :, :3], axis=-1).max())
        object_movement = float(np.linalg.norm(poses[:, :, :3] - poses[0, :, :3], axis=-1).max())
        gripper_change = bool(np.any(closed != closed[0]))
        verb, target = frame['verb'], frame.get('obj')
        checks = branch.get('checks', {})
        pre = branch.get('preconditions', checks.get('preconditions', {}))
        dz = ee[:, arm, 2] - ee[0, arm, 2]
        vertical = thresholds['vertical_motion_m']
        if verb in ('close', 'grasp'):
            require(not bool(closed[0, arm]) and bool(closed[-1, arm]) and gripper_change,
                    'Already-closed/static close or grasp is not a positive')
            if verb == 'grasp':
                require(target in names and bool(contacts[:, arm, names.index(target)].any()) and
                        checks.get('target_contact') is True, 'Grasp lacks raw target contact evidence')
        elif verb == 'release':
            require(bool(closed[0, arm]) and not bool(closed[-1, arm]) and pre.get('holding_target') is True,
                    'Release requires a held target and actual opening')
        elif verb in ('lift', 'lower'):
            require(pre.get('holding_target') is True and target in names, 'Held-object precondition missing')
            obj_z = poses[:, names.index(target), 2] - poses[0, names.index(target), 2]
            require(float(obj_z.max() if verb == 'lift' else -obj_z.min()) >= vertical, 'No required object vertical motion')
        elif verb in ('raise', 'press'):
            planned = branch.get('planned_delta')
            require(isinstance(planned, (int, float)) and not isinstance(planned, bool) and
                    math.isfinite(planned) and planned >= thresholds['press_raise_min_m'],
                    'Press/raise lacks registered planned displacement')
            required_vertical = max(thresholds['press_raise_min_m'], thresholds['press_raise_fraction'] * planned)
            require(float(dz.max() if verb == 'raise' else -dz.min()) >= required_vertical, 'No required EE vertical motion')
            if verb == 'press':
                require(pre.get('near_target') is True, 'Press precondition not satisfied')
                require(target in names, 'Press target missing')
                contact = contacts[:, arm, names.index(target)]
                require(not bool(contact[0]) and bool(contact[1:].any()) and checks.get('target_contact_edge') is True,
                        'Press lacks raw new target contact evidence')
        elif verb == 'hover':
            require(target in names, 'Hover target missing')
            obj = poses[-1, names.index(target), :3]
            before, after = np.linalg.norm(ee[0, arm, :3] - obj), np.linalg.norm(ee[-1, arm, :3] - obj)
            require(after < before and movement >= thresholds['actual_motion_m'], 'Stationary/nonapproaching hover')
            require(not bool(contacts[:, arm, names.index(target)].any()), 'Hover contacted the target')
        elif verb == 'push':
            require(target in names, 'Push target missing')
            require(pre.get('gripper_initially_open') is True and pre.get('target_not_held') is True,
                    'Push requires open gripper and an unheld target')
            target_pose = poses[:, names.index(target), :3]
            delta = target_pose - target_pose[0]
            contact = contacts[:, arm, names.index(target)]
            require(not bool(contact[0]) and bool(contact[1:].any()) and
                    checks.get('target_contact_edge') is True, 'Push lacks a raw new target contact')
            require(not bool(closed[:, arm].any()) and
                    bool((q[:, 6 if arm == 0 else 13] >= thresholds['push_min_open_command']).all()),
                    'Push closed or partially closed the gripper')
            require(float(np.linalg.norm(delta[-1, :2])) >= thresholds['push_min_xy_m'],
                    'Push target has no required final horizontal displacement')
            require(float(np.abs(delta[:, 2]).max()) <= thresholds['push_max_lift_m'],
                    'Push lifted/dropped the target instead of sliding it')
            # Direct target movement must occur while this gripper touches it;
            # merely bumping it once then unrelated settling is insufficient.
            in_contact = contact[1:] | contact[:-1]
            moved_at_contact = np.linalg.norm(np.diff(target_pose[:, :2], axis=0), axis=1)[in_contact].sum()
            require(float(moved_at_contact) >= thresholds['push_contact_motion_min_m'],
                    'Push lacks target displacement during direct gripper contact')
        else:
            raise Contract('No registered semantic validator for verb ' + verb)
    return dict(frames=n, ee_translation_max_m=movement, object_translation_max_m=object_movement,
                gripper_changed=gripper_change,
                actual_motion=movement >= thresholds['actual_motion_m'] or object_movement >= thresholds['actual_motion_m'] or gripper_change)


def validate_execution(candidate, receipt, receipt_path, plan_sha, thresholds):
    require(candidate['plan_status'] == 'candidate', 'Candidate was blocked at planning time')
    require(receipt.get('protocol') == EXECUTION and receipt.get('plan_sha256') == plan_sha, 'Execution protocol/plan SHA mismatch')
    require(receipt.get('simulation_verified') is True and receipt.get('simulation_status') == 'MEASURED' and
            receipt.get('pair_valid') is True, 'Synthetic/unverified execution is not a positive')
    for key in ('pair_id', 'task', 'episode', 'seed', 'step'):
        require(receipt.get(key) == candidate[key], 'Execution identity mismatch: ' + key)
    for key in ('true', 'alternative', 'source', 'split'):
        require(receipt.get(key) == candidate[key], 'Execution instruction/source/split differs: ' + key)
    a, b = frame_pair(candidate)
    states, resets, evidence = [], [], {}
    for name, frame in (('true', a), ('alternative', b)):
        branch = receipt['branches'][name]
        require(branch.get('status') == 'success' and branch.get('can_follow') is True,
                name + ' is failed/pending, not a positive')
        checks = branch.get('checks', {})
        preconditions = branch.get('preconditions', checks.get('preconditions', {}))
        require(isinstance(preconditions, dict) and bool(preconditions) and
                all(type(x) is bool and x for x in preconditions.values()), 'Empty/failed preconditions are not a positive')
        require(branch.get('plan_success', checks.get('plan_success')) is True and
                branch.get('semantic_success', checks.get('semantic_success')) is True and
                branch.get('preconditions_passed', checks.get('preconditions_passed')) is True,
                name + ' lacks explicit plan/semantic/precondition success')
        replay = branch['reset_replay']
        require(replay.get('independent') is True and replay.get('replay_to_step') == candidate['step'] and
                replay.get('expert_sha256') == candidate['source']['expert_sha256'] and
                isinstance(replay.get('reset_id'), str) and replay['reset_id'], 'Independent reset/replay proof missing')
        resets.append(replay['reset_id'])
        start = initial_state(branch); states.append(start)
        path = artifact_path(branch, receipt_path)
        evidence[name] = dict(artifact_path=str(path), artifact_sha256=branch['artifact']['sha256'],
                             **suffix_evidence(path, start, frame, branch, thresholds))
    require(resets[0] != resets[1], 'Branches reused the same reset execution')
    close_tree(states[0], states[1], thresholds['same_start_atol'])
    require(any(x['actual_motion'] for x in evidence.values()), 'Both branches are static pseudopositives')
    return evidence


def validate_plan_results(plan, plan_sha, receipts):
    by_id, errors = {}, []
    paths = [receipts] if receipts.is_file() else sorted(receipts.rglob('pair_result.json'))
    for path in paths:
        try:
            receipt = load(path)
            pair_id = receipt['pair_id']
            require(pair_id not in by_id, 'Duplicate execution receipts for ' + pair_id)
            by_id[pair_id] = (path, receipt)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(dict(path=str(path), error=str(error)))
    require(not errors, 'Malformed/duplicate execution receipts: ' + str(errors))
    known = {c['pair_id'] for c in plan['candidates']}
    require(set(by_id) <= known, 'Unplanned execution receipt')
    rows = []
    for candidate in plan['candidates']:
        row = dict(pair_id=candidate['pair_id'], split=candidate['split'], motion_type=candidate['motion_type'],
                   status='pending', positive=False, reasons=[])
        if candidate['plan_status'] == 'blocked':
            row.update(status='blocked', reasons=candidate['reasons'])
        elif candidate['pair_id'] in by_id:
            path, receipt = by_id[candidate['pair_id']]
            row.update(receipt_path=str(path.resolve()), receipt_sha256=digest(path),
                       branch_status={k: v.get('status') for k, v in receipt.get('branches', {}).items()})
            try:
                row['evidence'] = validate_execution(candidate, receipt, path, plan_sha, plan['thresholds'])
                row.update(status='positive_verified', positive=True)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                row.update(status='failure', reasons=[str(error)])
        rows.append(row)
    return dict(protocol='motion_pair_validation_v1', created_utc=now(), plan_sha256=plan_sha,
                train_data_modified=False, results=rows,
                summary=dict(counts=dict(collections.Counter(r['status'] for r in rows)),
                             positive_count=sum(r['positive'] for r in rows),
                             train_positive_count=sum(r['positive'] and r['split'] == 'train' for r in rows)))


def write_new(directory, filename, value):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / filename
    with path.open('x') as out:
        out.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--sources', nargs='+', type=Path, default=[ROOT/'eval/results/s3_cf_dev8_ep0_9', ROOT/'eval/results/s3_cf_dev8_ep10_29'])
    plan.add_argument('--panel', type=Path, default=ROOT/'eval/scene_panels/train_s200000')
    plan.add_argument('--episodes', help='Private episode range, e.g. 0-29')
    plan.add_argument('--out', required=True, type=Path)
    val = sub.add_parser('validate')
    val.add_argument('--plan', required=True, type=Path)
    val.add_argument('--receipts', required=True, type=Path)
    val.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    try:
        if args.command == 'plan':
            episodes = None
            if args.episodes:
                lo, hi = map(int, args.episodes.split('-'))
                require(0 <= lo <= hi, 'Invalid episode range')
                episodes = set(range(lo, hi + 1))
            value = make_plan(args.sources, args.panel, episodes)
            path = write_new(args.out, 'plan.json', value)
        else:
            value = load(args.plan); verify_plan(value)
            value = validate_plan_results(value, digest(args.plan), args.receipts)
            path = write_new(args.out, 'validation.json', value)
        print(json.dumps(dict(path=str(path.resolve()), sha256=digest(path), summary=value['summary'])))
        return 0
    except (Contract, OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps(dict(status='CONTRACT_ERROR', error=str(error))), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
