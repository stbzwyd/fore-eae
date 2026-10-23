"""Per-task follow / trajectory classes of grasp object swaps the RoboTwin expert could execute (s3_object_audit.py
joins), plus for the 'other' rollouts the closest approach (m) of the instructed arm to the instructed and the demo object.
  SIM python: python s3_object_pertask.py e0_b0_dev8 e0_s3v2_dev8
"""
import collections
import sys

import numpy as np

import s3_object_audit as audit
from s3_e0_compare import load

names = sys.argv[1:]
arms = [load(n) for n in names]
insts = [audit.instructions(n) for n in names]
expert = audit.expert_outcomes(['s3_cf_official_dev8'])
keys = [k for k in set.intersection(*(set(a) for a in arms)) if k[3] == 'object' and arms[0][k]['verb'] == 'grasp'
        and arms[0][k]['object'] is not None and expert.get((*k[:3], insts[0][k][0])) == 'followed']
for name, a, ins in zip(names, arms, insts):
    print(name)
    for task in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == task]
        c = collections.Counter(audit.trajectory_class(name, k, ins[k], bool(a[k]['object']), a[k]['success'] > 0) for k in ks)
        near = []
        for k in ks:
            if audit.trajectory_class(name, k, ins[k], bool(a[k]['object']), a[k]['success'] > 0) != 'other':
                continue
            row, objects = ins[k][1], ins[k][2]
            inst, demo = next((g, f) for f, g in zip(row['frames'], row['instruction_frames']) if f != g)
            arm = ('left', 'right').index(inst['arm'])
            with np.load(audit.HERE/'results'/name/k[0]/f'episode{k[1]:03d}'/f'step{k[2]}_object.npz') as z:
                ee, obj = z['ee'][:, arm], z['objects']
                d_i = np.linalg.norm(ee-obj[:, objects.index(inst['obj'])], axis=-1).min()
                d_d = np.linalg.norm(ee-obj[:, objects.index(demo['obj'])], axis=-1).min()
                gap = np.linalg.norm(obj[0, objects.index(inst['obj'])]-obj[0, objects.index(demo['obj'])])
                closed = bool(z['closed'][:, arm].any())
            near.append(f'{d_i:.2f}/{d_d:.2f}/{gap:.2f}{"c" if closed else ""}')
        print(f'  {task:22s} n={len(ks):3d} follow {c["follow"]:3d} ignored {c["ignored"]:3d} other {c["other"]:3d}  '
              f'other: min dist inst/demo/obj gap (c = gripper closed): {" ".join(near[:8])}')
