"""Check step_annotate.py replays against the recorded demos and map them to LeRobot episodes.

  python check_step_annotations.py --steps step_annotations/clean50      (openpi-fore-v2 python: needs h5py)

Per episode: replay frame count == hdf5 frames, max |replay qpos - joint_action/vector|, steps contiguous over
[0, frames). Adds <steps>/index.json: (task, episode) -> LeRobot episode_index and frame offset in lowdim.npz.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = next(p for p in HERE.parents if p.name == 'fore')/'v2/runs/20261019_pi05_control_confirmation/official_data'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=Path, required=True)
    parser.add_argument('--tol', type=float, default=1e-4)
    args = parser.parse_args()
    manifest = json.loads((DATA/'order_manifest.json').read_text())
    lengths = [json.loads(line)['length'] for line in (DATA/'lerobot/fore/robotwin2_clean50x50_official_pi05/meta/episodes.jsonl').read_text().splitlines()]
    starts = np.concatenate([[0], np.cumsum(lengths)])
    where = {}
    for index, e in enumerate(manifest['episodes']):
        task, name = Path(e['path']).parts[-3], Path(e['path']).parts[-2]
        where[task, int(name.split('_')[1])] = index
    report, index = {}, {}
    for path in sorted(args.steps.glob('*.json')):
        if path.name == 'index.json' or path.name.startswith('captions'): continue
        steps = json.loads(path.read_text()); task = steps['task']
        qpos = np.load(args.steps/f'{task}_qpos.npz')
        bad = []
        worst = 0.0
        for e in steps['episodes']:
            i = e['episode']
            with h5py.File(DATA/'raw'/task/'data'/f'episode{i}.hdf5', 'r') as f:
                recorded = f['joint_action/vector'][()]
            replay = qpos[f'episode{i}']
            spans = [(s['start'], s['end']) for s in e['steps']]
            contiguous = spans[0][0] == 0 and spans[-1][1] == e['frames'] and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
            err = float(np.abs(replay-recorded).max()) if replay.shape == recorded.shape else np.inf
            worst = max(worst, err)
            lerobot = where[task, i]
            if replay.shape != recorded.shape or err > args.tol or not contiguous or not e['success'] or lengths[lerobot] != e['frames']-1:
                bad.append(dict(episode=i, frames=e['frames'], recorded=len(recorded), err=err, contiguous=contiguous,
                                success=e['success'], lerobot_length=lengths[lerobot]))
            index[f'{task}/{i}'] = dict(lerobot_episode=lerobot, lerobot_start=int(starts[lerobot]), frames=e['frames']-1)
        report[task] = dict(episodes=len(steps['episodes']), bad=bad, max_qpos_err=worst)
        print(task, len(steps['episodes']), 'bad', len(bad), 'max_err', f'{worst:.2e}', bad[:3])
    (args.steps/'index.json').write_text(json.dumps(dict(check=report, episodes=index), indent=1)+'\n')


if __name__ == '__main__':
    main()
