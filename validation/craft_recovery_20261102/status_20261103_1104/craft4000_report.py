"""Read-only trace analysis of the completed80-scene CRAFT dev panel."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

E = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
OUT = E / 'validation/craft_recovery_20261102/status_20261103_1104/behavior'
sys.path.insert(0, str(E / 'eval'))
import e0_v11 as e0
import six_panel_report_20261027_r2 as six


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    thresholds = e0.calibration()
    expert = e0.expert_outcomes([e0.EXPERT_RUN])
    p90 = {task: row['p90'] for task, row in thresholds['tasks'].items()}
    reports = []
    provenance = {}
    for rep in (0, 1):
        names = [f'craftdev_20261101_fm42_e0_r{rep}', f'craftdev_20261101_obj14_full_4000_e0_r{rep}']
        roots = [E / 'eval/results' / name for name in names]
        specs = [read(root / 'spec.json') for root in roots]
        for root in roots:
            summary = read(root / 'summary.json')
            assert summary['complete'] and summary['episodes'] == summary['expected'] == 80
            for field in ('summary.json', 'spec.json', 'EXPERT_PANEL_BINDING.json', 'BATCH_LAUNCH.json'):
                provenance[str(root / field)] = sha(root / field)
        for field in ('tasks', 'episodes', 'execute', 'replicate'):
            assert specs[0].get(field) == specs[1].get(field), field
        assert all(ep % 2 == 1 for ep in specs[0]['episodes'])
        assert read(roots[0] / 'EXPERT_PANEL_BINDING.json') == read(roots[1] / 'EXPERT_PANEL_BINDING.json')
        for root in roots:
            launch = read(root / 'BATCH_LAUNCH.json')
            assert launch['machine'] == 'h20-4' and launch['noise_replicate'] == rep
        loaded = [e0.load(name, expert, p90) for name in names]
        arms = [row[0] for row in loaded]
        assert set(arms[0]) == set(arms[1])
        assert not any(d['missing_npz'] or d['empty_traces'] for _, d in loaded)
        detail = e0.build_report(names, arms, [row[1] for row in loaded], thresholds, False)
        assert not detail['paired_caption_or_frames_mismatches']
        e0.exclusive_json(OUT / f'rep{rep}.e0_v11.json', detail)
        kept = [key for key in sorted(arms[0]) if not any(arm[key]['trivial'] for arm in arms)]
        remaining = [key for key in kept if key[3] == 'motion' and arms[0][key]['motion_pair'] != 'grasp->push']
        panels = {label: six.named_stats(detail['cells'].get(cell), names) for label, cell in six.FIELDS.items()}
        panels['remaining_motion'] = six.named_stats(e0.paired_stats(remaining, arms, lambda row: row['motion_follow']), names)
        panels['all_motion_secondary'] = six.named_stats(detail['cells'].get('motion/judged_follow'), names)
        by_pair = {cell.split('/')[1]: six.named_stats(value, names)
                   for cell, value in detail['cells'].items()
                   if cell.startswith('motion/') and cell.endswith('/judged_follow') and len(cell.split('/')) == 3}
        triple = {}
        for pair in by_pair:
            keys = [key for key in kept if key[3] == 'motion' and arms[0][key]['motion_pair'] == pair
                    and all(arm[key]['motion_follow'] is not None for arm in arms)]
            triple[pair] = {}
            for name, arm in zip(names, arms):
                follow = sum(bool(arm[key]['motion_follow']) for key in keys)
                ignored = sum(not arm[key]['motion_follow'] and arm[key]['success'] for key in keys)
                triple[pair][name] = dict(n=len(keys), follow=follow, original_only=ignored,
                                          neither=len(keys)-follow-ignored,
                                          both=sum(arm[key]['motion_follow'] and arm[key]['success'] for key in keys))
        reports.append(dict(rep=rep, names=names, panels=panels, motion_by_pair=by_pair,
                            motion_three_way=triple, paired=detail['paired'], kept=detail['kept'],
                            excluded_trivial=detail['excluded_trivial'], diagnostics=detail['diagnostics']))
        atomic(OUT / 'progress.json', dict(completed_rep=rep, utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    combined = {}
    for label in reports[0]['panels']:
        n = sum(report['panels'][label]['n'] for report in reports)
        counts = [sum(report['panels'][label]['successes'][report['names'][i]] for report in reports) for i in (0,1)]
        combined[label] = dict(n=n, baseline=counts[0], craft=counts[1], delta_count=counts[1]-counts[0],
                               delta_pp=100*(counts[1]-counts[0])/n,
                               rep_deltas=[report['panels'][label]['successes'][report['names'][1]]-
                                           report['panels'][label]['successes'][report['names'][0]] for report in reports])
    combined_pairs = {}
    for pair in reports[0]['motion_by_pair']:
        n = sum(report['motion_by_pair'][pair]['n'] for report in reports)
        counts = [sum(report['motion_by_pair'][pair]['successes'][report['names'][i]] for report in reports) for i in (0,1)]
        combined_pairs[pair] = dict(n=n, baseline=counts[0], craft=counts[1], delta_count=counts[1]-counts[0],
                                    delta_pp=100*(counts[1]-counts[0])/n)
    for source in (Path(e0.__file__), Path(six.__file__), e0.OUT / 'b0_grasp_p90.json'):
        provenance[str(source)] = sha(source)
    result = dict(status='COMPLETE', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  machine='H20-4', panel='odd-scene dev80; two evaluation-noise repeats; training seed42',
                  repeats=reports, combined=combined, combined_motion_pairs=combined_pairs,
                  source_sha256=provenance, note='Combined counts retain repeated scenes, not independent160 scenes. No test result, no automatic stop.')
    e0.exclusive_json(OUT / 'CRAFT4000_DEV_E0.json', result)
    print(json.dumps(dict(status='COMPLETE', output=str(OUT / 'CRAFT4000_DEV_E0.json'), combined=combined,
                          combined_motion_pairs=combined_pairs)), flush=True)


if __name__ == '__main__':
    main()
