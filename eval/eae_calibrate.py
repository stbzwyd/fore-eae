"""Monitor calibration and detection quality from `log`-arm results.

  python eae_calibrate.py --results results/<log_arm> --quantile 0.9 --out thresholds_q90.json
  python eae_calibrate.py --rows results/<log_arm>/mlp_rows.jsonl --out thresholds_mlp_q90.json

Thresholds: per task and check offset k, the `quantile` of residual_k over chunks of *successful* episodes
(so the expected false-alarm rate on nominal chunks is about 1 - quantile); tasks with fewer than
--min-chunks such chunks use the pooled '*' threshold. Detection report: per-k AUROC of residual_k for
"this episode fails", over all chunks, and over the last chunk before the step limit / end.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with ties counted half
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5*(pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos)*len(neg)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, help='log-arm results dir')
    parser.add_argument('--rows', type=Path, help='jsonl of result-shaped rows instead (score_offline.py)')
    parser.add_argument('--quantile', type=float, default=0.9)
    parser.add_argument('--min-chunks', type=int, default=20)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert (args.results is None) != (args.rows is None), 'pass exactly one of --results / --rows'
    rows = ([json.loads(p.read_text()) for p in sorted(args.results.glob('*/episode*/result.json'))] if args.results
            else [json.loads(line) for line in args.rows.read_text().splitlines()])
    assert rows and all(r['arm'] == 'log' for r in rows), 'needs log-arm results'
    chunks = []  # (task, success, k, residual)
    for r in rows:
        for c in r['calls']:
            for k, v in c['residual'].items():
                chunks.append((r['task'], r['success'], int(k), float(v)))
    ks = sorted({c[2] for c in chunks})
    tasks = sorted({c[0] for c in chunks})
    nominal = lambda task, k: [v for t, s, kk, v in chunks if s and kk == k and (task == '*' or t == task)]
    thresholds = {'*': {str(k): float(np.quantile(nominal('*', k), args.quantile)) for k in ks}}
    for task in tasks:
        if all(len(nominal(task, k)) >= args.min_chunks for k in ks):
            thresholds[task] = {str(k): float(np.quantile(nominal(task, k), args.quantile)) for k in ks}
    report = dict(results=str(args.results or args.rows), episodes=len(rows), successes=sum(r['success'] for r in rows),
                  quantile=args.quantile, per_task_thresholds=sorted(t for t in thresholds if t != '*'), auroc={})
    for k in ks:
        sel = [(t, s, v) for t, s, kk, v in chunks if kk == k]
        # within-task normalisation removes between-task residual scale from the pooled AUROC
        med = {t: np.median([v for tt, s, v in sel if tt == t]) for t in tasks if any(tt == t for tt, _, _ in sel)}
        report['auroc'][str(k)] = dict(
            chunks=len(sel), failing=sum(not s for _, s, _ in sel),
            pooled=auroc([v for _, _, v in sel], [not s for _, s, _ in sel]),
            task_normalised=auroc([v/med[t] for t, _, v in sel], [not s for _, s, _ in sel]))
    args.out.write_text(json.dumps(thresholds, indent=2)+'\n')
    (args.out.with_suffix('.report.json')).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
