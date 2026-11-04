"""CPU-only task exposure metadata and E0 cohort summaries; no new predicates."""
import collections
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
OLD_CF = E / 'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def segment_exposure(directory):
    """Actual successful training segments, not attempted task families or negative captions."""
    path = Path(directory) / 'segments.json'
    if not path.exists():
        return dict(status='PENDING_SEGMENTS', path=str(path), tasks_with_positive_cf=None)
    rows = read(path)
    rows = rows if isinstance(rows, list) else rows['segments']
    counts = collections.defaultdict(collections.Counter)
    frames = collections.defaultdict(collections.Counter)
    for row in rows:
        kind = row['kind']
        counts[row['task']][kind] += 1
        frames[row['task']][kind] += row['hi'] - row['lo']
    by_kind = {kind: sorted(t for t, c in counts.items() if c[kind])
               for kind in ('true', 'arm', 'object', 'motion')}
    cf_tasks = sorted(set().union(*(set(by_kind[k]) for k in ('arm', 'object', 'motion'))))
    return dict(status='OBSERVED_SEGMENTS', path=str(path), sha256=sha(path),
                segments=len(rows), segments_by_task={t: dict(c) for t, c in sorted(counts.items())},
                frames_by_task={t: dict(c) for t, c in sorted(frames.items())},
                tasks_by_positive_kind=by_kind, tasks_with_positive_cf=cf_tasks,
                factual_only_in_cf_package=sorted(set(by_kind['true']) - set(cf_tasks)),
                negative_captions_are_not_positive_demonstrations=True)


def exposure_manifest(plan=None):
    plan = plan or read(HERE / 'EVAL_PLAN.json')
    train = read(HERE / 'TRAIN_DATA_MANIFEST.json')
    snapshot = HERE / 'MODEL_EXPOSURE_20261104.json'
    if snapshot.exists():
        # Small pinned evidence travels with the report code. H20 must not depend on
        # A100-only launch logs or reopen a 54GB package merely to label historical models.
        value = read(snapshot)
        value['historical_evidence_snapshot'] = dict(path=str(snapshot), sha256=sha(snapshot))
        expanded_path = Path(train['combined_cf_path'])
        shared = Path('/data/yandong_claude_xfer/fore_eae/training/cf_demos') / expanded_path.name
        if not (expanded_path/'segments.json').exists() and (shared/'segments.json').exists():
            expanded_path = shared
        expanded = segment_exposure(expanded_path)
        all_e0 = set(plan['cf_train_tasks16'] + plan['cf_unseen_tasks8'])
        for name in ('expanded_fm', 'expanded_bottleneck'):
            exposed = expanded['tasks_with_positive_cf']
            value['models'][name] = dict(expanded, intended_cf_task_families=plan['cf_train_tasks16'],
                e0_tasks_without_positive_cf=sorted(all_e0-set(exposed)) if exposed is not None else None,
                base_normal_demonstration_tasks=plan['tasks50'])
        return value
    old = segment_exposure(OLD_CF)
    expanded = segment_exposure(train['combined_cf_path'])
    ctrl_log = E / 'logs/train_s3B_ctrl_5k_g8.log'
    # Parse the original launch receipt, without importing a model or reading large tensors.
    launch_text = ctrl_log.read_text()
    ctrl = json.JSONDecoder().raw_decode(launch_text[launch_text.index('{'):])[0]
    if ctrl['cf_demos'] is not None:
        raise ValueError('ctrl42 provenance contradicts no-CF definition')
    motion_plan = E / 'training/motion_a100_20261027/plan.json'
    recipe = next(r for r in read(motion_plan)['recipes'] if r['name'] == 'motiona100_20261027_v2_push_s42')
    argv = recipe['argv']
    if Path(argv[argv.index('--cf-demos') + 1]).resolve() != OLD_CF.resolve():
        raise ValueError('fm42 CF source changed')
    bottle_source = E / 'training/craft_20261101_objective_fix/launch.py'
    if OLD_CF.name not in bottle_source.read_text():
        raise ValueError('bottleneck42 source no longer identifies expected CF package')
    all_e0 = sorted(set(plan['cf_train_tasks16'] + plan['cf_unseen_tasks8']))
    models = {
        'ctrl42': dict(tasks_with_positive_cf=[], tasks_by_positive_kind={k: [] for k in ('arm', 'object', 'motion')},
                       evidence=dict(path=str(ctrl_log), launch_cf_demos=None, launch_cf_fraction=ctrl['cf_fraction'])),
        'fm42': dict(old, evidence=dict(path=str(motion_plan), sha256=sha(motion_plan), cf_fraction=.25)),
        'bottleneck42': dict(old, evidence=dict(path=str(bottle_source), sha256=sha(bottle_source), cf_fraction=.25)),
        'expanded_fm': dict(expanded, intended_cf_task_families=plan['cf_train_tasks16']),
        'expanded_bottleneck': dict(expanded, intended_cf_task_families=plan['cf_train_tasks16']),
    }
    for model in models.values():
        exposed = model['tasks_with_positive_cf']
        model['e0_tasks_without_positive_cf'] = sorted(set(all_e0) - set(exposed)) if exposed is not None else None
        model['base_normal_demonstration_tasks'] = plan['tasks50']
    common16 = sorted(set(train['new_task_families']) | set(plan['cf_unseen_tasks8']))
    for name in ('ctrl42', 'fm42', 'bottleneck42'):
        if set(common16) & set(models[name]['tasks_with_positive_cf']):
            raise ValueError('Old-model common CF-unseen16 overlaps demonstrated CF')
    return dict(schema_version=1, models=models, common_old_model_cf_unseen16=common16,
                interpretation='CF-unseen excludes positive counterfactual demos; normal base demos were seen.',
                old_pairing_note='Old FM has check auxiliary losses; old bottleneck uses FM only. This is preliminary, not the new matched-recipe comparison.')


def cohorts(plan, exposure, names):
    groups = {'all_e0_tasks24': plan['cf_train_tasks16'] + plan['cf_unseen_tasks8'],
              'intended_cf_train_tasks16': plan['cf_train_tasks16'],
              'cf_unseen_tasks8': plan['cf_unseen_tasks8']}
    if set(names) <= {'ctrl42', 'fm42', 'bottleneck42'}:
        groups['old_models_common_cf_unseen16'] = exposure['common_old_model_cf_unseen16']
    for name in names:
        model = exposure['models'].get(name)
        if model is not None and model['tasks_with_positive_cf'] is not None:
            groups[name + '/actual_positive_cf_tasks'] = model['tasks_with_positive_cf']
            groups[name + '/actual_cf_unseen_tasks'] = model['e0_tasks_without_positive_cf']
    return groups


def mark_support(cell):
    """Do not count repeated noise as additional independent scenes."""
    cell['unique_conditions'] = cell['n']
    cell['independent_scene_clusters'] = cell['n_scenes']
    cell['below_30_conditions'] = cell['n'] < 30
    cell['below_30_scene_clusters'] = cell['n_scenes'] < 30
    cell['descriptive_only_small_support'] = cell['n'] < 30 or cell['n_scenes'] < 30
    cell['support_rule_is_reporting_only_not_execution_gate'] = True
    return cell


def grouped_report(v11, names, arms, diagnostics, thresholds, plan, exposure):
    out = {}
    group_defs = cohorts(plan, exposure, names)
    # Separate matched baseline comparisons: ctrl is informative, but FM is the method's baseline.
    comparisons = [('all_models_vs_first', names, arms, diagnostics)]
    if 'fm42' in names and 'bottleneck42' in names and names[0] != 'fm42':
        idx = [names.index(n) for n in ('fm42', 'bottleneck42')]
        comparisons.append(('bottleneck_vs_matched_fm', [names[i] for i in idx], [arms[i] for i in idx], [diagnostics[i] for i in idx]))
    if 'expanded_fm' in names and 'expanded_bottleneck' in names and names[0] != 'expanded_fm':
        idx = [names.index(n) for n in ('expanded_fm', 'expanded_bottleneck')]
        comparisons.append(('expanded_bottleneck_vs_matched_fm', [names[i] for i in idx], [arms[i] for i in idx], [diagnostics[i] for i in idx]))
    for comparison, cnames, carms, cdiag in comparisons:
        out[comparison] = {}
        for group, tasks in group_defs.items():
            selected = [{k: r for k, r in arm.items() if k[0] in tasks} for arm in carms]
            report = v11.build_report(cnames, selected, cdiag, thresholds, False)
            common = set.intersection(*(set(arm) for arm in selected))
            kept = [k for k in sorted(common) if not any(arm[k]['trivial'] for arm in selected)]
            keys = [k for k in kept if k[3] == 'motion' and selected[0][k]['motion_pair'] != 'grasp->push']
            cell = v11.paired_stats(keys, selected, lambda row: row['motion_follow'])
            if cell is not None:
                for field in ('means', 'ci95', 'delta_vs_first', 'delta_ci95', 'wins_losses', 'sign_p'):
                    cell[field] = dict(zip(cnames, cell[field]))
                cell.update(metric='motion_follow', higher_is_better=True, group_rows=len(keys))
                report['cells']['motion/remaining_judged_follow'] = cell
            for label, cell in report['cells'].items():
                mark_support(cell)
                if 'motion' in label and cell['metric'] == 'motion_follow':
                    cell['expert_feasibility'] = 'UNKNOWN_NOT_MEASURED; judged behavior does not establish expert feasibility'
            report.update(task_group=group, tasks=sorted(tasks), task_count=len(tasks),
                          observed_tasks=sorted({k[0] for arm in selected for k in arm}))
            out[comparison][group] = report
    return dict(schema_version=1, groups=out, model_exposure=exposure,
                inference='A-only gain does not identify memorization. Gain on CF-unseen tasks supports transfer of counterfactual instruction following to those tasks, not unrestricted generalization.',
                unit='One condition=(task,episode,step,condition); uncertainty resamples complete paired (task,episode) scenes. Noise repeats remain separate.',
                primary_panels=['arm/expert_followed', 'object/expert_followed_single/nearer',
                                'motion/grasp->push/judged_follow', 'motion/remaining_judged_follow',
                                'motion/judged_follow', 'step/all'],
                missing_or_unsupported_is_not_failure=True)


def format_groups(report):
    lines = ['# E0 CF exposure groups', '', report['inference'], '', report['unit'], '',
             'Cells with <30 unique conditions OR <30 independent scenes are descriptive only; this does not block evaluation.',
             'motion has behavioral judges but no counterfactual expert-feasibility labels.', '']
    for comparison, groups in report['groups'].items():
        lines += [f'## {comparison}', '']
        for group, value in groups.items():
            lines += [f'### {group}: {len(value["observed_tasks"])}/{value["task_count"]} task families observed', '',
                      '| Panel | Unique conditions | Scenes | Model: success%; difference vs first [95% CI] |',
                      '|---|---:|---:|---|']
            for label, cell in value['cells'].items():
                if label not in report['primary_panels'] and not (label.startswith('motion/') and label.endswith('/judged_follow')):
                    continue
                vals = []
                for name in value['names']:
                    lo, hi = cell['delta_ci95'][name]
                    vals.append(f'{name}: {100*cell["means"][name]:.1f}%; {100*cell["delta_vs_first"][name]:+.1f}pp [{100*lo:+.1f}, {100*hi:+.1f}]')
                flag = ' (descriptive)' if cell['descriptive_only_small_support'] else ''
                lines.append(f'| {label}{flag} | {cell["n"]} | {cell["n_scenes"]} | ' + '; '.join(vals) + ' |')
            lines += ['']
    return '\n'.join(lines) + '\n'
