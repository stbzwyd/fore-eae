#!/usr/bin/env python3
"""Extract state/action columns (no images) into features/lowdim.npz and check action/state time alignment.

Alignment: for lag L in 0..3, mean |action[i] - state[i+L]| over arm joints within episodes. The lag that
minimises it says which future observation a commanded target corresponds to (foresight offsets assume
"after executing k actions we observe frame t+k").
"""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eae_config  # noqa: E402

ROOT = eae_config.CONTROL/'official_data/lerobot'/eae_config.REPO_ID
ARM = np.r_[0:6, 7:13]


def main():
    files = sorted((ROOT/'data').glob('chunk-*/episode_*.parquet'))
    states, actions, index, episode = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=['observation.state', 'action', 'index', 'episode_index'])
        states.append(np.stack(t['observation.state'].to_numpy(zero_copy_only=False)))
        actions.append(np.stack(t['action'].to_numpy(zero_copy_only=False)))
        index.append(t['index'].to_numpy()); episode.append(t['episode_index'].to_numpy())
    index = np.concatenate(index); order = np.argsort(index)
    assert np.array_equal(index[order], np.arange(len(index)))
    states = np.concatenate(states)[order].astype(np.float32)
    actions = np.concatenate(actions)[order].astype(np.float32)
    episode = np.concatenate(episode)[order]
    np.savez(eae_config.FEATURES/'lowdim.npz', state=states, action=actions, episode=episode)
    report = {'frames': len(index), 'lag_mean_abs_arm': {}}
    for lag in range(4):
        same = episode[:len(episode)-lag] == episode[lag:]
        diff = np.abs(actions[:len(actions)-lag][same][:, ARM] - states[lag:][same][:, ARM])
        report['lag_mean_abs_arm'][lag] = float(diff.mean())
    report['best_lag'] = int(min(report['lag_mean_abs_arm'], key=report['lag_mean_abs_arm'].get))
    (eae_config.FEATURES/'lowdim.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
