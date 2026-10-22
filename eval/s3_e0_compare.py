"""Stage 3 E0 comparison: step-instruction following of several step_eval.py arms on the same scenes.

Per condition and rewritten-frame verb (the frame whose arm / object / target the instruction swaps), for each arm:
arm_follow / object_follow (step_e0_report.follow) and success (the demo step was done = instruction ignored for
counterfactuals). Only (task, episode, step, condition) rollouts present in every arm are counted (paired), and a
paired win/loss count of follow vs the first arm is given. 'feasible' marks the verbs whose counterfactuals the
RoboTwin expert can execute (eval/cf_expert.py runs: arm swaps on grasp / hover, object swaps on grasp / place);
other arm swaps fail a precondition (e.g. lift with the arm that does not hold the object).

  SIM python: python s3_e0_compare.py e0_b0_dev8 e0_s3v1_dev8 [e0_s3v2_dev8] [--json out.json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from step_e0_report import follow

HERE = Path(__file__).resolve().parent
FEASIBLE = {'arm': {'grasp', 'hover'}, 'object': {'grasp', 'place'}}


def load(name):
    out = {}
    for path in sorted((HERE/'results'/name).glob('*/episode*/result.json')):
        result = json.loads(path.read_text())
        if result.get('skipped'):
            continue
        for row in result['rollouts']:
            npz = path.parent/f"step{row['step']}_{row['condition']}.npz"
            if not npz.exists():
                continue
            with np.load(npz) as z:
                data = dict(ee=z['ee'], objects=z['objects'])
            arm_f, obj_f = follow(row, data, result['objects'])
            frames, inst = row['frames'], row.get('instruction_frames') or row['frames']
            changed = next((f for f, g in zip(frames, inst) if f != g), frames[0])
            out[result['task'], result['episode'], row['step'], row['condition']] = dict(
                verb=changed['verb'], success=float(row['success']), arm=arm_f, object=obj_f)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args()
    arms = [load(n) for n in args.names]
    keys = sorted(set.intersection(*(set(a) for a in arms)))
    cells = collections.defaultdict(list)
    for k in keys:
        cond, verb = k[3], arms[0][k]['verb']
        groups = [(cond, 'all'), (cond, verb)]
        if cond in FEASIBLE:
            groups.append((cond, 'feasible' if verb in FEASIBLE[cond] else 'infeasible'))
        for g in groups:
            cells[g].append(k)
    lines = [f'paired rollouts: {len(keys)} (' + ', '.join(f'{n}: {len(a)}' for n, a in zip(args.names, arms)) + ')', '',
             f"{'condition/verb':26s} {'n':>5s}  " + '  '.join(f'{n[:22]:>22s}' for n in args.names) + '   win/loss vs first']
    report = {}
    order = ['task', 'step', 'arm', 'object', 'motion']
    for (cond, verb) in sorted(cells, key=lambda g: (order.index(g[0]) if g[0] in order else 9, g[1] not in ('all', 'feasible', 'infeasible'), g[1])):
        ks = cells[cond, verb]
        metric = cond if cond in ('arm', 'object') else 'success'
        vals = [[a[k][metric] for k in ks if all(b[k][metric] is not None for b in arms)] for a in arms]
        n = len(vals[0])
        if not n:
            continue
        means = [float(np.mean(v)) for v in vals]
        wins = [(sum(x > y for x, y in zip(v, vals[0])), sum(x < y for x, y in zip(v, vals[0]))) for v in vals[1:]]
        succ = [float(np.mean([a[k]['success'] for k in ks])) for a in arms]
        label = f'{cond}/{verb}'
        name = 'follow' if metric != 'success' else 'success'
        lines.append(f'{label:26s} {n:5d}  ' + '  '.join(f'{name} {m:.3f} (s {s:.2f})'.rjust(22) for m, s in zip(means, succ))
                     + '   ' + ' '.join(f'{w}/{l}' for w, l in wins))
        report[label] = dict(n=n, metric=name, means=dict(zip(args.names, means)), demo_step_success=dict(zip(args.names, succ)),
                             wins_losses=dict(zip(args.names[1:], wins)))
    print('\n'.join(lines))
    if args.json:
        args.json.write_text(json.dumps(dict(names=args.names, paired=len(keys), cells=report), indent=1)+'\n')


if __name__ == '__main__':
    main()
