"""E0 report: step-level instruction following of one step_eval.py arm (results/<name>).

Per (task, condition) over all (scene, step) rollouts:
  success  : the true step was completed (for counterfactual instructions: the policy did the demo step anyway,
             i.e. ignored the instruction)
  chunk_l2 : mean |first chunk - first chunk under the true step caption| (same noise, radians)
and for counterfactual rollouts whether the robot went where the instruction said:
  arm    : the instructed arm moved its end effector > 5 cm and further than the demo step's arm
  object : the instructed entity was approached more (start distance - closest distance) than the demo step's one;
           entity distance is from the acting arm's end effector (object swap) or from the manipulated object
           (target swap)
The same measures under the true step caption (instructed = demo entity) are the reference.

  python step_e0_report.py --name e0_b0 [--json out.json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOVED = 0.05


def approach(trace, start, target):
    d = np.linalg.norm(trace - target, axis=-1)
    return float(np.linalg.norm(start - target[0]) - d.min())


def follow(row, data, objects):
    """(arm_follow, object_follow) of one rollout; None where the instruction does not swap that slot."""
    frames, instructed = row['frames'], row.get('instruction_frames')
    if not instructed or len(frames) != len(instructed) or not len(data['ee']):
        return None, None
    ee, obj = data['ee'], data['objects']
    arm_follow = object_follow = None
    for true, inst in zip(frames, instructed):
        if true['arm'] != inst['arm']:
            moved = {a: float(np.linalg.norm(ee[:, i] - ee[0, i], axis=-1).max()) for i, a in enumerate(('left', 'right'))}
            arm_follow = moved[inst['arm']] > MOVED and moved[inst['arm']] > moved[true['arm']]
        arm = ('left', 'right').index(inst['arm'])
        for slot in ('obj', 'target'):
            a, b = true.get(slot), inst.get(slot)
            if a is None or b is None or a == b or a not in objects or b not in objects:
                continue
            if slot == 'obj':
                source = ee[:, arm]
            elif true.get('obj') in objects:
                source = obj[:, objects.index(true['obj'])]
            else:
                continue
            gains = [approach(source, source[0], obj[:, objects.index(o)]) for o in (b, a)]
            object_follow = gains[0] > gains[1]
    return arm_follow, object_follow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--json', type=Path, default=None)
    args = parser.parse_args()
    root = HERE/'results'/args.name
    table = collections.defaultdict(lambda: collections.defaultdict(list))
    drift, skipped = [], []
    for path in sorted(root.glob('*/episode*/result.json')):
        result = json.loads(path.read_text())
        if result.get('skipped'):  # the expert's plan failed on the scene (step_eval.py)
            skipped.append(f"{result['task']}/{result['episode']}"); continue
        objects = result['objects']
        traces = {}
        for row in result['rollouts']:
            npz = path.parent/f"step{row['step']}_{row['condition']}.npz"
            if npz.exists():
                traces[row['step'], row['condition']] = np.load(npz)
        for row in result['rollouts']:
            data = traces.get((row['step'], row['condition']))
            cell = table[result['task'], row['condition']]
            cell['success'].append(float(row['success']))
            drift.append(row['replay_drift'])
            ref = traces.get((row['step'], 'step'))
            if data is not None and ref is not None:
                cell['chunk_l2'].append(float(np.abs(data['first_chunk'] - ref['first_chunk']).mean()))
            if data is not None:
                arm_f, obj_f = follow(row, data, objects)
                if arm_f is not None: cell['arm_follow'].append(float(arm_f))
                if obj_f is not None: cell['object_follow'].append(float(obj_f))
    out = {}
    tasks = sorted({t for t, _ in table})
    conditions = [c for c in ('task', 'step', 'arm', 'object', 'motion') if any((t, c) in table for t in tasks)]
    metrics = ('success', 'chunk_l2', 'arm_follow', 'object_follow')
    for key in [*tasks, 'all']:
        for c in conditions:
            cells = [table[t, c] for t in tasks] if key == 'all' else [table[key, c]]
            out[f'{key}/{c}'] = {m: dict(n=sum(len(x[m]) for x in cells),
                                         mean=float(np.mean([v for x in cells for v in x[m]])) if any(x[m] for x in cells) else None)
                                 for m in metrics}
    print(f"{'task/condition':40s}" + ''.join(f'{m:>18s}' for m in metrics))
    for k, v in out.items():
        print(f'{k:40s}' + ''.join(f"{'-' if v[m]['mean'] is None else format(v[m]['mean'], '.3f')} (n={v[m]['n']})".rjust(18) for m in metrics))
    print(f'replay drift (m): max {max(drift, default=0):.4f} mean {np.mean(drift) if drift else 0:.4f}')
    print(f'skipped scenes (expert failed): {len(skipped)} {skipped}')
    if args.json:
        args.json.write_text(json.dumps(dict(name=args.name, cells=out, replay_drift_max=max(drift, default=0), skipped=skipped), indent=1)+'\n')


if __name__ == '__main__':
    main()
