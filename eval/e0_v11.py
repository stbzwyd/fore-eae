"""E0 v1.1 offline paired report; existing experiments and evaluation helpers are read-only.

  OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 SIM e0_v11.py RUN [RUN ...] --label NAME [--legacy]

Outputs are exclusively created under results/e0_v11. The B0 grasp-distance calibration is shared by every
invocation. Legacy mode reproduces s3_e0_compare's key intersection, verb groups and metrics. Normal mode
removes a key if ANY arm's saved rollout is trivial and replaces verb-level feasibility with expert outcomes.
CIs resample scenes (task, episode), keeping every arm and every step within a scene paired. Sign-test W/L
always means the metric increased/decreased, including ignore rates (where a decrease is better).
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from s3_e0_compare import FEASIBLE
from s3_motion_follow import judge, trivial
from s3_object_audit import expert_outcomes
from step_e0_report import follow

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'e0_v11'
BASELINE = 'e0_b0_dev8'
BOOTSTRAPS, BOOTSTRAP_SEED = 2000, 0
EXPERT_RUN = 's3_cf_official_dev8'
EXPERT_LABELS = ('followed', 'plan_failed', 'not_followed', 'precondition', 'unsupported', 'unchecked', 'error', 'missing')


def exclusive_json(path, value):
    """Never replace an existing result, including on a repeated label."""
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def calibration():
    """One frozen calibration from successful, single-frame B0 step-condition grasps only."""
    path = OUT / 'b0_grasp_p90.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result.get('source') != BASELINE or result.get('definition') != 'successful_single_frame_step_grasp_min_distance_p90':
            raise ValueError(f'incompatible calibration cache: {path}')
        return result
    distances = collections.defaultdict(list)
    for p in sorted((HERE / 'results' / BASELINE).glob('*/episode*/result.json')):
        res = json.loads(p.read_text())
        if res.get('skipped'):
            continue
        for row in res['rollouts']:
            frames = row['frames']
            if row['condition'] != 'step' or not row['success'] or len(frames) != 1 or frames[0]['verb'] != 'grasp':
                continue
            frame = frames[0]
            if frame.get('obj') not in res['objects']:
                continue
            npz = p.parent / f"step{row['step']}_step.npz"
            if not npz.exists():
                continue
            with np.load(npz) as z:
                ee, obj = z['ee'], z['objects']
            if not len(ee):
                continue
            arm = ('left', 'right').index(frame['arm'])
            value = float(np.linalg.norm(ee[:, arm] - obj[:, res['objects'].index(frame['obj'])], axis=-1).min())
            distances[res['task']].append(dict(episode=res['episode'], step=row['step'], minimum_distance=value))
    if not distances:
        raise ValueError('B0 calibration has no successful step grasps')
    result = dict(source=BASELINE, definition='successful_single_frame_step_grasp_min_distance_p90',
                  tasks={task: dict(n=len(rows), p90=float(np.percentile([r['minimum_distance'] for r in rows], 90)), rows=rows)
                         for task, rows in sorted(distances.items())})
    result['calibration_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    exclusive_json(path, result)
    return result


def end_metrics(row, result, data, p90):
    """Endpoint proxies; eligibility is restricted to expert-followed rows when cells are formed."""
    frames, inst = row['frames'], row.get('instruction_frames')
    if len(frames) != 1 or not inst or len(inst) != 1 or not len(data['ee']):
        return {}
    true, requested = frames[0], inst[0]
    objects = result['objects']
    end = data['objects'][-1]
    if true['verb'] == 'grasp' and true.get('obj') != requested.get('obj') and all(f.get('obj') in objects for f in (true, requested)):
        arm = ('left', 'right').index(requested['arm'])
        ee = data['ee'][-1, arm]
        instructed = float(np.linalg.norm(ee - end[objects.index(requested['obj'])]))
        demo = float(np.linalg.norm(ee - end[objects.index(true['obj'])]))
        threshold = p90.get(result['task'])
        return dict(verb='grasp', nearer=bool(instructed < demo),
                    grasp_like=bool(data['closed'][-1, arm] and instructed <= threshold) if threshold is not None else None)
    if true['verb'] == 'place' and true.get('target') != requested.get('target'):
        actor = requested.get('obj')
        targets = (true.get('target'), requested.get('target'))
        if actor in objects and all(t in objects for t in targets):
            position = end[objects.index(actor)]
            distances = [np.linalg.norm(position - end[objects.index(t)]) for t in targets]
            return dict(verb='place', nearer=bool(distances[1] < distances[0]))
    return {}


def load(name, expert, p90):
    """Keep row/result/path metadata; avoid decompressing candidate tensors not used by these metrics."""
    root = HERE / 'results' / name
    if not root.is_dir():
        raise ValueError(f'input run does not exist: {root}')
    out, skipped, missing, empty = {}, [], [], []
    for p in sorted(root.glob('*/episode*/result.json')):
        result = json.loads(p.read_text())
        if result.get('skipped'):
            skipped.append(f"{result['task']}/{result['episode']}")
            continue
        for row in result['rollouts']:
            key = (result['task'], result['episode'], row['step'], row['condition'])
            path = p.parent / f"step{row['step']}_{row['condition']}.npz"
            if not path.exists():
                missing.append(key)
                continue
            with np.load(path) as z:
                data = {k: z[k] for k in ('ee', 'objects', 'closed')}
            af, of = follow(row, data, result['objects'])
            frames, inst = row['frames'], row.get('instruction_frames') or row['frames']
            true, requested = next(((f, g) for f, g in zip(frames, inst) if f != g), (frames[0], inst[0]))
            has_trace = bool(len(data['ee']) and len(data['objects']))
            if not has_trace:
                empty.append(key)
            record = dict(row=row, result=result, npz=str(path), verb=true['verb'], success=bool(row['success']),
                          arm=None if af is None else bool(af), object=None if of is None else bool(of),
                          trivial=trivial(result, row['step'], row, data['objects'][0]) if has_trace else False,
                          expert=expert.get((*key[:3], row['instruction']), 'missing'),
                          motion_follow=judge(true, requested, row, data, result, row['step'])
                          if row['condition'] == 'motion' and has_trace else None,
                          motion_pair=f"{true['verb']}->{requested['verb']}",
                          end=end_metrics(row, result, data, p90) if row['condition'] == 'object' else {})
            if key in out:
                raise ValueError(f'duplicate key in {name}: {key}')
            out[key] = record
    if not out:
        raise ValueError(f'input run has no available rollouts: {name}')
    return out, dict(loaded=len(out), skipped_scenes=skipped, missing_npz=missing, empty_traces=empty)


def sign_test(wins, losses):
    """Exact two-sided binomial sign test, ties omitted; no scipy."""
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n)) if n else 1.0


def paired_stats(keys, arms, getter):
    eligible = [(key, [getter(arm[key]) for arm in arms]) for key in keys]
    eligible = [(key, values) for key, values in eligible if all(v is not None for v in values)]
    if not eligible:
        return None
    keys, values = zip(*eligible)
    values = np.asarray(values, dtype=float)
    if not np.isin(values, [0, 1]).all():
        raise ValueError('E0 metrics must be binary')
    scenes = sorted({key[:2] for key in keys})
    scene_index = {scene: i for i, scene in enumerate(scenes)}
    counts = np.zeros(len(scenes), dtype=np.int64)
    successes = np.zeros((len(scenes), len(arms)), dtype=float)
    for key, row in zip(keys, values):
        index = scene_index[key[:2]]
        counts[index] += 1
        successes[index] += row
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(scenes), size=(BOOTSTRAPS, len(scenes)))
    boot = successes[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    means = values.mean(axis=0)
    ci = np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()
    delta_ci = np.quantile(boot - boot[:, :1], [0.025, 0.975], axis=0).T.tolist()
    wins_losses = [(int((values[:, i] > values[:, 0]).sum()), int((values[:, i] < values[:, 0]).sum())) for i in range(len(arms))]
    return dict(n=len(keys), n_scenes=len(scenes), means=means.tolist(), ci95=ci,
                delta_vs_first=(means-means[0]).tolist(), delta_ci95=delta_ci, wins_losses=wins_losses,
                sign_p=[sign_test(w, l) for w, l in wins_losses])


def build_report(names, arms, diagnostics, thresholds, legacy):
    common = sorted(set.intersection(*(set(a) for a in arms)))
    excluded = [key for key in common if any(a[key]['trivial'] for a in arms)] if not legacy else []
    excluded_set = set(excluded)
    kept = [key for key in common if key not in excluded_set]
    cells, rejected = {}, {}

    def add(label, keys, getter, metric, lower=False):
        value = paired_stats(keys, arms, getter)
        if value is None:
            rejected[label] = dict(group_rows=len(keys), reason='no paired non-null metric labels')
            return
        value.update(metric=metric, higher_is_better=not lower, group_rows=len(keys),
                     means=dict(zip(names, value['means'])), ci95=dict(zip(names, value['ci95'])),
                     delta_vs_first=dict(zip(names, value['delta_vs_first'])),
                     delta_ci95=dict(zip(names, value['delta_ci95'])),
                     wins_losses=dict(zip(names, value['wins_losses'])), sign_p=dict(zip(names, value['sign_p'])))
        cells[label] = value

    # Preserve the complete legacy table (including per-verb rows) for a direct audit against v5.
    groups = collections.defaultdict(list)
    for key in kept:
        cond, verb = key[3], arms[0][key]['verb']
        groups[cond, 'all'].append(key)
        groups[cond, verb].append(key)
        if legacy and cond in FEASIBLE:
            groups[cond, 'feasible' if verb in FEASIBLE[cond] else 'infeasible'].append(key)
    order = {'task': 0, 'step': 1, 'arm': 2, 'object': 3, 'motion': 4}
    for (cond, group), keys in sorted(groups.items(), key=lambda item: (order.get(item[0][0], 9), item[0][1] != 'all', item[0][1])):
        metric = cond if cond in ('arm', 'object') else 'success'
        add(f'{cond}/{group}', keys, lambda r, m=metric: r[m], 'follow' if metric != 'success' else ('ignore' if cond == 'motion' else 'success'),
            lower=cond == 'motion')

    for cond in ('arm', 'object'):
        keys = [key for key in kept if key[3] == cond and all(a[key]['expert'] == 'followed' for a in arms)]
        add(f'{cond}/expert_followed', keys, lambda r, c=cond: r[c], 'follow')
        for verb in sorted({arms[0][key]['verb'] for key in keys}):
            add(f'{cond}/{verb}/expert_followed', [key for key in keys if arms[0][key]['verb'] == verb], lambda r, c=cond: r[c], 'follow')

    # End-state metrics have a shared paired eligibility set: every arm is expert-followed and single-frame.
    endpoint = [key for key in kept if key[3] == 'object' and all(a[key]['expert'] == 'followed' and a[key]['end'] for a in arms)]
    if not legacy:
        add('object/expert_followed_single/nearer', endpoint, lambda r: r['end'].get('nearer'), 'nearer')
    for verb in ('grasp', 'place'):
        vk = [key for key in endpoint if all(a[key]['end']['verb'] == verb for a in arms)]
        for metric in ('nearer', 'grasp_like') if verb == 'grasp' else ('nearer',):
            getter = lambda r, m=metric: r['end'].get(m)
            label = f'object/{verb}/expert_followed_single/{metric}'
            add(label, vk, getter, metric)
            for task in sorted({key[0] for key in vk}):
                add(f'{label}/{task}', [key for key in vk if key[0] == task], getter, metric)
    motion = [key for key in kept if key[3] == 'motion']
    add('motion/judged_follow', motion, lambda r: r['motion_follow'], 'motion_follow')
    for pair in sorted({arms[0][key]['motion_pair'] for key in motion}):
        add(f'motion/{pair}/judged_follow', [key for key in motion if arms[0][key]['motion_pair'] == pair], lambda r: r['motion_follow'], 'motion_follow')

    distribution = {}
    for name, arm in zip(names, arms):
        distribution[name] = {}
        for cond in ('arm', 'object'):
            counts = collections.Counter(arm[key]['expert'] for key in kept if key[3] == cond)
            distribution[name][cond] = {label: counts[label] for label in EXPERT_LABELS}
    mismatch = [key for key in kept if any((a[key]['row']['instruction'], a[key]['row']['frames'], a[key]['row'].get('instruction_frames')) !=
                                          (arms[0][key]['row']['instruction'], arms[0][key]['row']['frames'], arms[0][key]['row'].get('instruction_frames')) for a in arms[1:])]
    return dict(schema_version=1, protocol='legacy' if legacy else 'E0 v1.1', names=names,
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), paired=len(common),
                kept=len(kept), excluded_trivial=len(excluded), excluded_by_condition=dict(collections.Counter(k[3] for k in excluded)),
                excluded_keys=excluded, diagnostics=dict(zip(names, diagnostics)), expert_distribution=distribution,
                paired_caption_or_frames_mismatches=mismatch, calibration=thresholds,
                statistics=dict(bootstrap_unit=['task', 'episode'], bootstrap_samples=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED,
                                ci='percentile95', sign_test='exact two-sided Binomial(n_discordant,0.5), ties omitted',
                                wins_losses='metric higher/lower than first arm, regardless of preferred direction'),
                caveats=['Pairing follows legacy (task, episode, step, condition); shared expert identity is not enforced.',
                         'Expert plan_failed is a planner outcome, not proof of physical impossibility.',
                         'motion judge is imported unchanged: its 2 cm raise->press threshold has known borderline false positives.',
                         'End-state nearer and grasp_like are proxies and do not establish a stable grasp.',
                         'End-state eligibility and expert-followed metrics require eligibility in every arm.'],
                cells=cells, omitted_cells=rejected)


def format_report(report):
    names = report['names']
    lines = [f"{report['protocol']} paired rollouts: {report['paired']}; removed(any arm trivial): {report['excluded_trivial']}; kept: {report['kept']}",
             f"bootstrap: {BOOTSTRAPS} paired scene resamples; seed={BOOTSTRAP_SEED}; 95% percentile CI", 
             'W/L = metric higher/lower vs first; ignore rates prefer LOWER. p = exact two-sided sign test.',
             f"shared B0 grasp p90 calibration: {report['calibration']['calibration_sha256']}", '']
    for task, value in report['calibration']['tasks'].items():
        lines.append(f"  p90 {task}: {value['p90']:.9f} m (n={value['n']})")
    lines.extend(['', 'metric | n | scenes | ' + ' | '.join(names)])
    for label, cell in report['cells'].items():
        values = []
        for i, name in enumerate(names):
            lo, hi = cell['ci95'][name]
            value = f"{cell['means'][name]:.3f} [{lo:.3f},{hi:.3f}]"
            if i:
                w, l = cell['wins_losses'][name]
                dlo, dhi = cell['delta_ci95'][name]
                value += f" W/L={w}/{l} p={cell['sign_p'][name]:.6g} delta={cell['delta_vs_first'][name]:+.3f} [{dlo:+.3f},{dhi:+.3f}]"
            values.append(value)
        lines.append(f"{label} | {cell['n']} | {cell['n_scenes']} | " + ' | '.join(values))
    lines.extend(['', 'Expert outcome distributions after protocol filtering:'])
    for name in names:
        for cond, counts in report['expert_distribution'][name].items():
            lines.append(f"  {name}/{cond}: {json.dumps(counts, sort_keys=True)}")
    lines.extend(['', f"caption/frames mismatched paired keys: {len(report['paired_caption_or_frames_mismatches'])}",
                  f"excluded by condition: {report['excluded_by_condition']}", '', 'Caveats:'])
    lines.extend(f'- {value}' for value in report['caveats'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--label', required=True)
    parser.add_argument('--legacy', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.label):
        parser.error('label must be a filename component')
    if any(Path(name).name != name or name in ('.', '..') for name in args.names):
        parser.error('run names must be directory names under eval/results')
    if len(set(args.names)) != len(args.names):
        parser.error('duplicate run names')
    OUT.mkdir(exist_ok=True)
    stem = args.label + ('_legacy' if args.legacy else '')
    paths = [OUT / f'{stem}.{suffix}' for suffix in ('json', 'txt')]
    if any(p.exists() for p in paths):
        parser.error(f'output label already exists: {stem}')
    thresholds = calibration()
    p90 = {task: value['p90'] for task, value in thresholds['tasks'].items()}
    expert = expert_outcomes([EXPERT_RUN])
    loaded = [load(name, expert, p90) for name in args.names]
    report = build_report(args.names, [item[0] for item in loaded], [item[1] for item in loaded], thresholds, args.legacy)
    output = format_report(report)
    exclusive_json(paths[0], report)
    with paths[1].open('x') as stream:
        stream.write(output)
    print(output, end='')


if __name__ == '__main__':
    main()
