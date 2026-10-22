"""Pack the followed step segments of eval/cf_expert.py runs into the training set read by CfDemoDataset
(code/pi05/src/openpi/training/data_loader.py).

A segment is one executed step (move k) of one variant: 'true' (the demo's own step caption; followed, or unchecked
when its verb has no outcome check) or a counterfactual (arm / object swap) the expert followed. Outcomes are judged
as in eval/cf_expert_report.py (hover re-judged).
Frames follow the collect convention (qpos every frame, action[t] = qpos[t+1]); cf_expert --stride 1 stores the
three cameras for every frame. Writes to --out:
  images.npy    (frames, 3 cameras [head, left, right], 240, 320, 3) uint8
  state.npy     (frames, 14) float32 qpos
  segments.json [{lo, hi (global frames), caption, negatives, group, task, episode, step, variant, kind, source}]
negatives = captions of the other variants of the same step (+ the demo caption for counterfactuals): instructions
this segment does not follow. group = segments that start from the same state (same task, episode, step).

  SIM python (imports eval/cf_expert.py): python build_cf_demos.py --out cf_demos/dev8_v1 ../eval/results/s3_cf_dev8_ep0_9 ...
"""
import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import cf_expert_report  # noqa: E402

CAMERAS = ('head', 'left', 'right')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    segments, problems = [], collections.Counter()
    for run in args.runs:
        for path in sorted(run.resolve().glob('*/episode*/result.json')):
            result = json.loads(path.read_text())
            rows = result.get('rows', [])
            by_step = collections.defaultdict(list)
            for r in rows:
                by_step[r['step']].append(r)
            for r in rows:
                o = cf_expert_report.outcome(r)
                # the demo's own step is a valid demonstration also when its verb has no outcome check
                usable = o == 'followed' or (r['kind'] == 'true' and o == 'unchecked' and r.get('plan_success'))
                if r['kind'] not in ('true', 'arm', 'object') or not usable:
                    continue
                npz = path.parent / f"step{r['step']}_{r['variant']}.npz"
                if not npz.exists():
                    problems['missing npz'] += 1; continue
                negatives = {o['caption'] for o in by_step[r['step']]} - {r['caption']}
                if r['kind'] != 'true':
                    negatives.add(r['demo_caption'])
                negatives.discard(r['caption'])
                segments.append(dict(npz=str(npz), caption=r['caption'], negatives=sorted(negatives),
                                     group=f"{result['task']}/{result['episode']}/{r['step']}", task=result['task'],
                                     episode=result['episode'], step=r['step'], variant=r['variant'], kind=r['kind'],
                                     source=run.name))
    # first pass: frame counts (every frame must carry its three images)
    kept, total = [], 0
    for s in segments:
        with np.load(s['npz']) as z:
            n, shots = len(z['qpos']), z['shot_frames']
        if n < 2 or not np.array_equal(shots, np.arange(n)):
            problems['short or strided'] += 1; continue
        s.update(lo=total, hi=total + n)
        total += n
        kept.append(s)
    args.out.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(args.out / 'images.npy', mode='w+', dtype=np.uint8, shape=(total, 3, 240, 320, 3))
    state = np.zeros((total, 14), np.float32)
    for s in kept:
        with np.load(s.pop('npz')) as z:
            state[s['lo']:s['hi']] = z['qpos']
            for c, name in enumerate(CAMERAS):
                images[s['lo']:s['hi'], c] = z[name]
    images.flush()
    np.save(args.out / 'state.npy', state)
    (args.out / 'segments.json').write_text(json.dumps(kept, indent=0) + '\n')
    counts = collections.Counter((s['task'], s['kind']) for s in kept)
    summary = dict(runs=[str(r) for r in args.runs], frames=total, segments=len(kept), problems=dict(problems),
                   per_task_kind={f'{t}/{k}': n for (t, k), n in sorted(counts.items())},
                   frames_per_kind={k: sum(s['hi'] - s['lo'] for s in kept if s['kind'] == k) for k in ('true', 'arm', 'object')})
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
