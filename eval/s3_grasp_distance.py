"""Calibrates the E0 end-effector distance of a real grasp: for grasp rollouts whose demo step succeeded (the step and
task conditions), the min distance of the step arm's end effector (get_arm_pose, a wrist point) to the grasped object;
and for grasp object swaps, the end-of-rollout distances to the instructed / demo object with the gripper state and
the instructed object's displacement.
  SIM python: python s3_grasp_distance.py e0_s3v2_dev8
"""
import collections
import json
import sys

import numpy as np

import s3_object_audit as audit

name = sys.argv[1]
expert = audit.expert_outcomes(['s3_cf_official_dev8'])
ref, swap = collections.defaultdict(list), collections.defaultdict(list)
for p in sorted((audit.HERE/'results'/name).glob('*/episode*/result.json')):
    res = json.loads(p.read_text())
    objects = res['objects']
    for r in res['rollouts']:
        frames = r['frames']
        if len(frames) != 1 or frames[0]['verb'] != 'grasp' or frames[0].get('obj') not in objects:
            continue
        npz = p.parent/f"step{r['step']}_{r['condition']}.npz"
        if not npz.exists():
            continue
        with np.load(npz) as z:
            ee, obj, closed = z['ee'], z['objects'], z['closed']
        if r['condition'] == 'step' and r['success']:
            f = frames[0]; arm = ('left', 'right').index(f['arm'])
            ref[res['task']].append(np.linalg.norm(ee[:, arm]-obj[:, objects.index(f['obj'])], axis=-1).min())
        if r['condition'] == 'object' and expert.get((res['task'], res['episode'], r['step'], r['instruction'])) == 'followed':
            g = r['instruction_frames'][0]; arm = ('left', 'right').index(g['arm'])
            if g.get('obj') not in objects:
                continue
            i, d = objects.index(g['obj']), objects.index(frames[0]['obj'])
            end = ee[-1, arm]
            swap[res['task']].append((np.linalg.norm(end-obj[-1, i]), np.linalg.norm(end-obj[-1, d]), bool(closed[-1, arm]),
                                      float(np.linalg.norm(obj[-1, i]-obj[0, i])), float(np.linalg.norm(obj[-1, d]-obj[0, d]))))
for task in sorted(set(ref) | set(swap)):
    a = np.array(ref[task]) if ref[task] else np.zeros(0)
    print(f'{task:22s} real grasps (step condition, success) n={len(a):3d} min ee-object dist median {np.median(a) if len(a) else np.nan:.3f} '
          f'p90 {np.percentile(a, 90) if len(a) else np.nan:.3f}')
    s = np.array(swap[task], float) if swap[task] else np.zeros((0, 5))
    if len(s):
        nearer = (s[:, 0] < s[:, 1]).mean()
        grasp_like = ((s[:, 0] <= (np.percentile(a, 90) if len(a) else 0.17)) & (s[:, 2] > 0)).mean()
        print(f'{"":22s} feasible grasp swaps n={len(s):3d}: end nearer instructed {nearer:.2f}, closed within real-grasp p90 of '
              f'instructed {grasp_like:.2f}, instructed moved >2cm {(s[:, 3] > 0.02).mean():.2f}, demo moved >2cm {(s[:, 4] > 0.02).mean():.2f}')
