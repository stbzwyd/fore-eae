"""Score a bolt-on MLP monitor offline on the episodes of a `log` arm (same chunks the EAE head was scored on).

  python score_offline.py --results results/logA_eae_dev8 --mlp ../checkpoints/mlp_baseline_s42/mlp.pt \
      --out results/logA_eae_dev8/mlp_rows.jsonl

Needs foresight.npz (written by eae_run.py for log/monitor arms). Writes one row per episode in the shape of
result.json (task, success, calls[].residual) so eae_calibrate.py --rows can consume it; only episodes with a
foresight record are scored, and the EAE rows restricted to the same episodes go to <out>.eae.jsonl.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import eae_run
import eae_serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--mlp', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    predict, offsets = eae_serve.load_mlp(args.mlp)
    residual = eae_run.Residual(offsets)
    mlp_rows, eae_rows = [], []
    for path in sorted(args.results.glob('*/episode*/result.json')):
        record = path.with_name('foresight.npz')
        if not record.exists():
            continue
        row, data = json.loads(path.read_text()), np.load(record)
        assert list(data['offsets']) == list(offsets) and len(data['z0']) == len(row['calls'])
        calls = []
        for i, call in enumerate(row['calls']):
            z0 = data['z0'][i].astype(np.float32)
            pred = predict(z0, data['actions'][i], data['state'][i])
            scored = {}
            for k in call['residual']:
                z = data['z'][i][offsets.index(int(k))].astype(np.float32)
                assert np.isfinite(z).all(), (path, i, k)
                scored[k] = residual(int(k), pred, z0, z)
            calls.append(dict(residual=scored))
        mlp_rows.append(dict(task=row['task'], episode=row['episode'], success=row['success'], arm='log', calls=calls))
        eae_rows.append({k: row[k] for k in ('task', 'episode', 'success', 'arm', 'calls')})
    args.out.write_text(''.join(json.dumps(r)+'\n' for r in mlp_rows))
    args.out.with_suffix('.eae.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in eae_rows))
    print(json.dumps(dict(episodes=len(mlp_rows), successes=sum(r['success'] for r in mlp_rows))))


if __name__ == '__main__':
    main()
