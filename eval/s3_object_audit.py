"""Is the E0 object-swap ceiling a simulator / expert limit? Joins every E0 rollout of a swap condition (arm / object)
with the eval/cf_expert.py outcome of the same counterfactual caption on the same scene and step (the RoboTwin
expert executing that instruction), and reports each arm's follow rate per expert outcome:
  followed     the expert could do it
  plan_failed  cuRobo / grasp_actor found no plan (e.g. a one-arm grasp of the pot, an object out of reach)
  not_followed the expert executed but the semantic check failed
  precondition / unsupported   not simulated
The cf_expert run must cover the same scenes as the E0 runs (official eval seeds): s3_cf_official_dev8 is
cf_expert.py on scene_panels/official_dev8 (make_official_panel.py), seeded with the E0 expert caches.
Grasp object-swap rollouts are also classified by their trajectory (npz ee / closed / objects):
  follow   approached the instructed object more than the demo object (step_e0_report.follow)
  ignored  not follow and the demo step succeeded
  stalled  the instructed arm's end effector moved < 5 cm
  reached  came within 5 cm of the instructed object (not follow: approached the demo object even more)
  other

  SIM python: python s3_object_audit.py e0_b0_dev8 e0_s3v1_dev8 e0_s3v2_dev8 [--cf s3_cf_official_dev8]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

import cf_expert_report
from s3_e0_compare import load

HERE = Path(__file__).resolve().parent


def expert_outcomes(runs):
    out = {}
    for run in runs:
        for p in sorted((HERE/'results'/run).glob('*/episode*/result.json')):
            res = json.loads(p.read_text())
            for r in res.get('rows', []):
                if r['kind'] in ('arm', 'object'):
                    out[res['task'], res['episode'], r['step'], r['caption']] = cf_expert_report.outcome(r)
    return out


def instructions(name):
    out = {}
    for p in sorted((HERE/'results'/name).glob('*/episode*/result.json')):
        res = json.loads(p.read_text())
        for r in res.get('rollouts', []):
            out[res['task'], res['episode'], r['step'], r['condition']] = (r['instruction'], r, res['objects'])
    return out


def trajectory_class(name, key, rec, follow, success):
    if follow:
        return 'follow'
    if success:
        return 'ignored'
    row, objects = rec[1], rec[2]
    inst = next(g for f, g in zip(row['frames'], row['instruction_frames']) if f != g)
    arm = ('left', 'right').index(inst['arm'])
    with np.load(HERE/'results'/name/key[0]/f'episode{key[1]:03d}'/f'step{key[2]}_object.npz') as z:
        ee, obj = z['ee'][:, arm], z['objects'][:, objects.index(inst['obj'])]
    if np.linalg.norm(ee-ee[0], axis=-1).max() < 0.05:
        return 'stalled'
    if np.linalg.norm(ee-obj, axis=-1).min() < 0.05:
        return 'reached'
    return 'other'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    parser.add_argument('--cf', nargs='+', default=['s3_cf_official_dev8'])
    args = parser.parse_args()
    arms = [load(n) for n in args.names]
    inst = instructions(args.names[0])
    expert = expert_outcomes(args.cf)
    keys = sorted(set.intersection(*(set(a) for a in arms)))
    cells = collections.defaultdict(list)
    for k in keys:
        if k[3] not in ('arm', 'object'):
            continue
        o = expert.get((*k[:3], inst[k][0]), 'no_cf_row')
        verb = arms[0][k]['verb']
        cells[k[3], verb, o].append(k)
        cells[k[3], 'all', o].append(k)
    print(f"{'condition/verb/expert':40s} {'n':>4s}  " + '  '.join(f'{n[:14]:>14s}' for n in args.names))
    for (cond, verb, o), ks in sorted(cells.items()):
        ks = [k for k in ks if all(a[k][cond] is not None for a in arms)]
        if not ks:
            continue
        print(f'{cond}/{verb}/{o:20s}'.ljust(40) + f' {len(ks):4d}  ' + '  '.join(f'{np.mean([a[k][cond] for k in ks]):14.3f}' for a in arms))
    classes = ('follow', 'ignored', 'stalled', 'reached', 'other')
    print('\nobject/grasp rollouts by expert outcome, trajectory classes ' + ' / '.join(classes))
    insts = [instructions(n) for n in args.names]
    for o in sorted({c[2] for c in cells if c[:2] == ('object', 'grasp')}):
        ks = [k for k in cells['object', 'grasp', o] if arms[0][k]['object'] is not None]
        for name, a, ins in zip(args.names, arms, insts):
            c = collections.Counter(trajectory_class(name, k, ins[k], bool(a[k]['object']), a[k]['success'] > 0) for k in ks)
            print(f'  {o:14s} n={len(ks):3d}  {name:16s} ' + ' / '.join(str(c[x]) for x in classes))
    per_task = collections.defaultdict(collections.Counter)
    for (cond, verb, o), ks in cells.items():
        if cond == 'object' and verb == 'grasp':
            for k in ks:
                per_task[k[0]][o] += 1
    print('\nobject/grasp expert outcomes per task:')
    for t, c in sorted(per_task.items()):
        print(f'  {t:22s} ' + ', '.join(f'{o} {n}' for o, n in sorted(c.items())))


if __name__ == '__main__':
    main()
