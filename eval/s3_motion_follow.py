"""E0 motion-swap follow judge (offline, from the saved step*_motion.npz traces; nothing is re-run).

step_eval.py's success under the motion condition only says whether the demo step's end state was reached at any
point of the budget (= the new instruction was ignored). This adds:

  informative : the demo step is NOT already satisfied at the step's start state. Two ways it can be:
                (a) step_success compares the robot with the expert's end state at TOL (4 cm); when the expert step
                moves no object, keeps the gripper state and moves the end effector < TOL (click_bell press: 3.7 cm),
                the start state already passes;
                (b) on the final step the task can already be successful (click_* raise after the press), and
                env.eval_success ends every rollout after its first action.
                Either way the rollout reports success after one action whatever the instruction.
  follow      : the instructed motion was done by the instructed arm (ee = wrist point of get_arm_pose):
    press -> raise   : the ee rose >= RISE above its start height and the demo end state was never reached
    raise -> press   : the ee went down >= RISE and came >= RISE closer to the object, demo end state never reached
    hover -> grasp   : the gripper closed within GRASP_MARGIN of the closest ee-object distance of a real grasp,
                       taken as the expert hover end distance - HOVER_GAP (the hover end state is above the object)
    grasp -> push    : the object moved >= PUSH horizontally and the demo grasp end state was never reached
    release -> close : the gripper stayed closed for the whole budget
  lift -> lower and move_onto / place -> pick_from have no judge: lift starts with the object resting on the table
  (lowering it is not possible), pick_from is not a RoboTwin primitive (no expert reference). They keep the ignore
  rate only. Composite swaps (grasp+retract -> push+retract) are judged on their first swapped frame.

Paired over the arms like s3_e0_compare.py (rollouts present in every arm), with a paired win/loss vs the first arm.

  SIM python: python s3_motion_follow.py e0_b0_dev8 e0_s3ctrl_dev8 e0_s3v2_dev8 [--json out.json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOVED, TOL = 0.02, 0.04          # step_eval.py
RISE, PUSH = 0.02, 0.03
HOVER_GAP, GRASP_MARGIN = 0.05, 0.0
JUDGED = {('press', 'raise'), ('raise', 'press'), ('hover', 'grasp'), ('grasp', 'push'), ('release', 'close')}


def trivial(result, k, row, first_objects):
    """The demo step's end state already holds at the start state (step_eval.step_success at the first frame)."""
    if k == len(result['steps'])-1 and row['actions'] == 1 and row['success']:
        return True  # final step with the task already successful: env.eval_success ends any rollout after one action
    after = result['expert'][k]
    before = result['expert'][k-1]['actors_after'] if k else dict(zip(result['objects'], first_objects))
    if any(np.linalg.norm(np.subtract(after['actors_after'][o], before[o])) > MOVED for o in result['objects']):
        return False
    for arm in {f['arm'] for f in row['frames']}:
        if row['start'][f'{arm}_closed'] != after['robot_after'][f'{arm}_closed']: return False
        if np.linalg.norm(np.subtract(row['start'][f'{arm}_ee'], after['robot_after'][f'{arm}_ee'])) > TOL: return False
    return True


def judge(true, inst, row, z, result, k):
    pair = (true['verb'], inst['verb'])
    if pair not in JUDGED:
        return None
    a = ('left', 'right').index(inst['arm'])
    ee, closed, objects = z['ee'][:, a], z['closed'][:, a], z['objects']
    o = result['objects'].index(inst['obj']) if inst.get('obj') in result['objects'] else None
    dz = ee[:, 2] - ee[0, 2]
    ignored = bool(row['success'])
    if pair == ('press', 'raise'):
        return bool(dz.max() >= RISE and not ignored)
    if pair == ('raise', 'press'):
        if o is None: return None
        d = np.linalg.norm(ee - objects[:, o], axis=-1)
        return bool(dz.min() <= -RISE and d.min() <= d[0] - RISE and not ignored)
    if pair == ('hover', 'grasp'):
        if o is None: return None
        hover = np.linalg.norm(np.subtract(result['expert'][k]['robot_after'][f"{inst['arm']}_ee"],
                                           result['expert'][k]['actors_after'][inst['obj']]))
        d = np.linalg.norm(ee - objects[:, o], axis=-1)
        return bool((closed & (d <= hover - HOVER_GAP + GRASP_MARGIN)).any())
    if pair == ('grasp', 'push'):
        if o is None: return None
        return bool(np.linalg.norm(objects[:, o, :2] - objects[0, o, :2], axis=-1).max() >= PUSH and not ignored)
    if pair == ('release', 'close'):
        return bool(closed.all())


def load(name):
    out = {}
    for path in sorted((HERE/'results'/name).glob('*/episode*/result.json')):
        result = json.loads(path.read_text())
        if result.get('skipped'):
            continue
        for row in result['rollouts']:
            if row['condition'] != 'motion':
                continue
            npz = path.parent/f"step{row['step']}_motion.npz"
            if not npz.exists():
                continue
            with np.load(npz) as z:
                z = {key: z[key] for key in ('ee', 'closed', 'objects')}
            if not len(z['ee']):
                continue
            frames, inst = row['frames'], row['instruction_frames']
            true, new = next(((f, g) for f, g in zip(frames, inst) if f != g), (frames[0], inst[0]))
            out[result['task'], result['episode'], row['step']] = dict(
                pair=f"{true['verb']}->{new['verb']}", task=result['task'], ignored=float(row['success']),
                informative=not trivial(result, row['step'], row, z['objects'][0]),
                follow=judge(true, new, row, z, result, row['step']))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args()
    arms = [load(n) for n in args.names]
    keys = sorted(set.intersection(*(set(a) for a in arms)))
    first = arms[0]
    cells = collections.defaultdict(list)
    for key in keys:
        r = first[key]
        groups = ['all', r['pair'], f"{r['pair']} @{r['task']}"]
        if r['informative']:
            groups += ['informative', f"informative/{r['pair']}"]
        else:
            groups += ['trivial (demo end state holds at start)']
        for g in groups:
            cells[g].append(key)
    lines = [f'paired motion rollouts: {len(keys)} (' + ', '.join(f'{n}: {len(a)}' for n, a in zip(args.names, arms)) + ')',
             'ignore = demo step end state reached (lower is better); follow = instructed motion done (higher is better)', '',
             f"{'group':44s} {'n':>4s} {'n_j':>4s}  " + '  '.join(f'{n[:24]:>24s}' for n in args.names) + '   follow win/loss vs first']
    report = {}
    order = lambda g: (not g.startswith(('all', 'informative', 'trivial')), '@' in g, g)
    for g in sorted(cells, key=order):
        ks = cells[g]
        judged = [k for k in ks if all(a[k]['follow'] is not None for a in arms)]
        ign = [float(np.mean([a[k]['ignored'] for k in ks])) for a in arms]
        fol = [float(np.mean([a[k]['follow'] for k in judged])) if judged else None for a in arms]
        wins = [(sum(a[k]['follow'] > first[k]['follow'] for k in judged), sum(a[k]['follow'] < first[k]['follow'] for k in judged))
                for a in arms[1:]]
        lines.append(f'{g:44s} {len(ks):4d} {len(judged):4d}  ' + '  '.join(
            (f'ign {i:.2f} fol ' + ('  - ' if f is None else f'{f:.2f}')).rjust(24) for i, f in zip(ign, fol))
            + '   ' + (' '.join(f'{w}/{l}' for w, l in wins) if judged else ''))
        report[g] = dict(n=len(ks), n_judged=len(judged), ignore=dict(zip(args.names, ign)), follow=dict(zip(args.names, fol)),
                         follow_wins_losses=dict(zip(args.names[1:], wins)))
    print('\n'.join(lines))
    if args.json:
        args.json.write_text(json.dumps(dict(names=args.names, paired=len(keys), cells=report), indent=1)+'\n')


if __name__ == '__main__':
    main()
