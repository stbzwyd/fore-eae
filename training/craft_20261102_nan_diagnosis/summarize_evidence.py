"""Read-only summarization of captured per-leaf diagnostic receipts.

Never infer parameter corruption solely from the scalar kernel norm. A report
without post-update leaves is incomplete, including an initialization failure.
"""
from pathlib import Path
import argparse
import json
import math


def summarize_update(record):
    phases = {}
    bad = []
    negative_variances = []
    for phase in ('pre', 'post'):
        groups = {}
        for group, rows in record.get(phase, {}).items():
            groups[group] = dict(
                leaves=len(rows),
                elements=sum(math.prod(row['shape']) for row in rows),
                dtypes=sorted({row['dtype'] for row in rows}),
                finite=all(row['finite'] for row in rows) if rows else None,
            )
            for row in rows:
                if not row['finite']:
                    bad.append(dict(phase=phase, group=group, **row))
                if group == 'opt_state' and '.nu' in row['path'] and row.get('min', 0) < 0:
                    negative_variances.append(dict(phase=phase, **row))
        phases[phase] = groups
    metrics = record.get('metrics', {})
    complete = all(
        phases[phase].get(group, {}).get('leaves', 0) > 0
        for phase, group in (
            ('pre', 'params'), ('pre', 'grads'), ('pre', 'opt_state'),
            ('post', 'params'), ('post', 'opt_state'),
        )
    )
    classification = ('INCOMPLETE_UPDATE' if not complete else
                      'LEAF_NONFINITE' if bad else
                      'METRIC_ONLY_NONFINITE' if not all(math.isfinite(v) for v in metrics.values()) else
                      'ALL_CAPTURED_LEAVES_AND_METRICS_FINITE')
    return dict(step=record['step'], stage=record.get('stage'), classification=classification,
                phases=phases, metrics=metrics, bad_leaves=bad,
                negative_adam_variances=negative_variances)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt', type=Path)
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    terminal = attempt / 'CHAIN_TERMINAL.json'
    evidence = attempt / 'H20_UPDATE_EVIDENCE.json'
    report = dict(attempt=str(attempt), exact_historical_batch_replay=False,
                  limitation='Original failed batches and optimizer state were not saved; '
                             'unseeded auxiliary data sampling prevents exact reconstruction.')
    if terminal.exists():
        report['terminal'] = json.loads(terminal.read_text())
    else:
        report['terminal'] = None
    if evidence.exists():
        values = json.loads(evidence.read_text())
        report['updates'] = [summarize_update(v) for k, v in sorted(values.items())
                             if k.startswith('UPDATE_') and k.endswith('.json')]
    else:
        report['updates'] = []
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == '__main__':
    main()
