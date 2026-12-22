"""New, CPU-only six-panel readout. Reuses frozen E0 v1.1 definitions.

Each invocation writes a new immutable label. Incomplete evaluations remain
WAIT; they are never compared as if their completed task mixtures were equal.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

import e0_v11 as e0

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'six_panel_20261027'
FIELDS = {
    'arm': 'arm/expert_followed',
    'object_endpoint': 'object/expert_followed_single/nearer',
    'grasp_push': 'motion/grasp->push/judged_follow',
    'step': 'step/all',
}


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def named_stats(stats, names):
    if stats is None:
        return {'status': 'NO_ELIGIBLE_PAIRED_ROWS', 'n': 0}
    result = dict(stats)
    for key in ('means', 'ci95', 'delta_vs_first', 'delta_ci95', 'wins_losses', 'sign_p'):
        if isinstance(result[key], list):
            result[key] = dict(zip(names, result[key], strict=True))
    result['successes'] = {n: round(result['means'][n] * result['n']) for n in names}
    result['status'] = 'COMPLETE'
    return result


def six_e0(names):
    roots = [HERE / 'results' / n for n in names]
    summaries = [read(r / 'summary.json') for r in roots]
    progress = {n: s for n, s in zip(names, summaries, strict=True)}
    if not all(s.get('complete') and s.get('episodes') == s.get('expected') == 160 for s in summaries):
        return {'status': 'WAIT_E0_COMPLETE', 'progress': progress}, None
    # Read the existing shared calibration. This helper never regenerates it.
    calibration = e0.OUT / 'b0_grasp_p90.json'
    if not calibration.is_file():
        raise ValueError('Shared frozen B0 calibration is missing')
    thresholds = e0.calibration()
    expert = e0.expert_outcomes([e0.EXPERT_RUN])
    p90 = {task: row['p90'] for task, row in thresholds['tasks'].items()}
    loaded = [e0.load(name, expert, p90) for name in names]
    arms = [row[0] for row in loaded]
    report = e0.build_report(names, arms, [row[1] for row in loaded], thresholds, False)
    if report['paired_caption_or_frames_mismatches']:
        raise ValueError('E0 paired captions/frames differ; no six-panel comparison')
    if any(set(arms[0]) != set(a) for a in arms[1:]):
        raise ValueError('E0 raw key coverage differs; inspect before pairing')
    if any(d['missing_npz'] or d['empty_traces'] for _, d in loaded):
        raise ValueError('E0 trace coverage incomplete despite summary.complete')
    kept = [k for k in sorted(arms[0]) if not any(a[k]['trivial'] for a in arms)]
    remaining = [k for k in kept if k[3] == 'motion' and arms[0][k]['motion_pair'] != 'grasp->push']
    panels = {label: named_stats(report['cells'].get(cell), names) for label, cell in FIELDS.items()}
    panels['remaining_motion'] = named_stats(e0.paired_stats(remaining, arms, lambda r: r['motion_follow']), names)
    panels['all_motion_secondary'] = named_stats(report['cells'].get('motion/judged_follow'), names)
    panels['object_endpoint']['definition'] = 'expert-followed single-object endpoint nearer proxy; not stable grasp'
    for label, expected in [('grasp_push', 174), ('remaining_motion', 116), ('all_motion_secondary', 290)]:
        panels[label]['nominal_panel_n'] = expected
        panels[label]['nominal_count_matches'] = panels[label]['n'] == expected
    by_verb = {cell.split('/')[1]: named_stats(value, names)
               for cell, value in report['cells'].items()
               if cell.startswith('motion/') and cell.endswith('/judged_follow') and len(cell.split('/')) == 3}
    return {'status': 'COMPLETE', 'names': names, 'panels': panels,
            'motion_by_pair': by_verb,
            'paired': report['paired'], 'kept': report['kept'],
            'excluded_trivial': report['excluded_trivial'], 'statistics': report['statistics'],
            'diagnostics': report['diagnostics'],
            'caveats': report['caveats'], 'calibration_sha256': sha(calibration)}, report


def whole_task(names):
    roots = [HERE / 'results' / n for n in names]
    summaries = [read(r / 'summary.json') for r in roots]
    specs = [read(r / 'spec.json') for r in roots]
    maps, hashes = [], {}
    for root in roots:
        rows = {}
        for p in sorted(root.glob('*/episode*/result.json')):
            row = read(p)
            key = (row['task'], row['episode'])
            if key in rows:
                raise ValueError('Duplicate whole-task scene key')
            rows[key] = row
            hashes[str(p)] = sha(p)
        maps.append(rows)
        for name in ('spec.json', 'summary.json'):
            p = root / name
            if p.is_file():
                hashes[str(p)] = sha(p)
    progress = {name: {'completed': len(rows), 'successes': sum(bool(r['success']) for r in rows.values())}
                for name, rows in zip(names, maps, strict=True)}
    if not all(s.get('complete') and s.get('episodes') == s.get('expected') == 160 for s in summaries):
        return {'status': 'WAIT_E1_COMPLETE', 'progress': progress}
    clean = lambda s: {k: v for k, v in s.items() if k not in ('name', 'checkpoint', 'out')}
    expected = {(t, ep) for t in specs[0].get('tasks', []) for ep in specs[0].get('episodes', [])}
    if (len(expected) != 160 or any(set(rows) != expected for rows in maps) or
            not specs[0] or clean(specs[0]) != clean(specs[1])):
        raise ValueError('Whole-task coverage/protocol differs')
    samplers = []
    for root in roots:
        ready = list(root.glob('server*_ready.json'))
        values = {json.dumps({k: read(p).get('metadata', {}).get(k)
                              for k in ('denoise_steps', 'horizon')}, sort_keys=True) for p in ready}
        if not ready or len(values) != 1:
            raise ValueError('Whole-task sampler identity is absent or inconsistent')
        for p in ready:
            metadata = read(p).get('metadata', {})
            if any(not isinstance(metadata.get(k), (int, float)) or metadata[k] <= 0
                   for k in ('denoise_steps', 'horizon')):
                raise ValueError('Whole-task sampler metadata lacks valid denoising/horizon')
            hashes[str(p)] = sha(p)
        samplers.append(values)
    if samplers[0] != samplers[1]:
        raise ValueError('Whole-task denoising/horizon differs')
    for key in expected:
        left, right = [rows[key] for rows in maps]
        if not all(r.get('complete') is True for r in (left, right)):
            raise ValueError('Unfinished whole-task row')
        if any(left.get(f) != right.get(f) for f in ('seed', 'language', 'execute', 'arm', 'variant', 'replicate')):
            raise ValueError('Whole-task scene seed/instruction/protocol mismatch')
    stats = named_stats(e0.paired_stats(sorted(expected), maps, lambda r: bool(r['success'])), names)
    stats.update(names=names, source_sha256=hashes, task_type='standard; not variant whole-task')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-e0', required=True)
    parser.add_argument('--method-e0', required=True)
    parser.add_argument('--baseline-e1', required=True)
    parser.add_argument('--method-e1', required=True)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    for value in vars(args).values():
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
            parser.error('Run names and label must be filename components')
    OUT.mkdir(exist_ok=True)
    target = OUT / (args.label + '.json')
    full = OUT / (args.label + '.e0_v11.json')
    if target.exists() or full.exists():
        parser.error('Immutable report label already exists')
    e0_result, detail = six_e0([args.baseline_e0, args.method_e0])
    e1_result = whole_task([args.baseline_e1, args.method_e1])
    if detail is not None:
        e0.exclusive_json(full, detail)
    report = dict(protocol='six_paired_panels_v1', created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  status='COMPLETE' if e0_result['status'] == e1_result['status'] == 'COMPLETE' else 'PARTIAL',
                  e0=e0_result, whole_task=e1_result,
                  e0_details=str(full) if detail is not None else None,
                  source_sha256={str(p): sha(p) for p in [Path(__file__), Path(e0.__file__)]},
                  note='Caller registry must bind same-data same-machine baselines; this helper verifies rollout pairing, not training-recipe equivalence. Single-seed estimates do not measure training-seed uncertainty')
    e0.exclusive_json(target, report)
    print(json.dumps({'status': report['status'], 'output': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
