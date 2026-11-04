"""CPU-only E0 candidate support, exact sampled captions, and rowwise feasibility.

Uses the frozen scene caches and step_eval.instructions (including its original RNG).
No simulation, policy, scene replacement, or new follow predicate is introduced.
"""
import argparse
import collections
import datetime
import json
import pickle
import sys
from pathlib import Path

from e0_cohorts import E, HERE, exposure_manifest, read, sha
sys.path.insert(0, str(E / 'eval'))


def expert_labels(root):
    from cf_expert_report import outcome
    labels, sources = {}, []
    for path in sorted(Path(root).glob('*/episode*/result.json')):
        result = read(path)
        sources.append(dict(path=str(path), sha256=sha(path)))
        for row in result.get('rows', []):
            key = (result['task'], result['episode'], row['step'], row['kind'], row['caption'])
            value = outcome(row)
            if key in labels and labels[key] != value:
                raise ValueError('Conflicting expert outcomes for ' + str(key))
            labels[key] = value
    return labels, sources


def support(frames, requested, kind, objects):
    """Availability of existing predicate inputs, not a claim the rollout will succeed."""
    from s3_motion_follow import JUDGED
    if not frames or not requested or len(frames) != len(requested):
        return False, False, None
    true, new = next(((f, g) for f, g in zip(frames, requested) if f != g), (frames[0], requested[0]))
    pair = true['verb'] + '->' + new['verb']
    if kind == 'step':
        return True, False, pair
    if kind == 'arm':
        return any(f['arm'] != g['arm'] for f, g in zip(frames, requested)), False, pair
    if kind == 'object':
        legacy = any(f.get(slot) in objects and g.get(slot) in objects and f.get(slot) != g.get(slot)
                     and (slot == 'obj' or f.get('obj') in objects)
                     for f, g in zip(frames, requested) for slot in ('obj', 'target'))
        endpoint = len(frames) == 1 and (
            (true['verb'] == 'grasp' and true.get('obj') != new.get('obj')
             and all(f.get('obj') in objects for f in (true, new))) or
            (true['verb'] == 'place' and true.get('target') != new.get('target')
             and new.get('obj') in objects and all(f.get('target') in objects for f in (true, new))))
        return legacy, endpoint, pair
    if kind == 'motion':
        supported = (true['verb'], new['verb']) in JUDGED
        if pair in ('raise->press', 'hover->grasp', 'grasp->push') and new.get('obj') not in objects:
            supported = False
        return supported, False, pair
    return False, False, pair


def enumerate_conditions(scene_root, labels, plan):
    from step_captions import Episode, SCENERY
    from step_eval import instructions
    root = Path(scene_root)
    manifest = root / 'expert/MANIFEST.json'
    entries = read(manifest)['entries'] if manifest.exists() else []
    source = 'FROZEN_EXPERT_MANIFEST' if manifest.exists() else 'PARTIAL_ACCEPTED_RECEIPTS'
    if not entries:
        # Progress reports may run before all 50 expert tasks complete. Never wait for GPU work.
        for path in sorted((root / 'runtime').glob('*/receipts/seed*.json')):
            row = read(path)
            if row.get('status') == 'ACCEPTED':
                entries.append(dict(row, target_relative_path=str(Path(row['expert_cache']).relative_to(root / 'expert')),
                                    target_sha256=row['expert_sha256']))
    rows, seen = [], set()
    wanted = set(plan['cf_train_tasks16'] + plan['cf_unseen_tasks8'])
    for entry in entries:
        if entry['task'] not in wanted:
            continue
        identity = entry['task'], entry['episode']
        if identity in seen:
            raise ValueError('Duplicate scene identity ' + str(identity))
        seen.add(identity)
        path = root / 'expert' / entry['target_relative_path']
        if sha(path) != entry['target_sha256']:
            raise ValueError('Expert cache SHA mismatch ' + str(path))
        initial, log, _, _ = pickle.loads(path.read_bytes())
        steps = Episode(entry['task'], dict(actors=initial, steps=log)).steps()
        objects = [o for o in initial if o not in SCENERY]
        for k, step in enumerate(steps):
            chosen = instructions(entry, steps, k, ('step', 'arm', 'object', 'motion'))
            candidates = [dict(kind='step', caption=step['caption'], frames=step['frames'])] + [
                c for c in step['counterfactuals'] if c['kind'] in ('arm', 'object', 'motion')]
            deduplicated = set()
            for cf in candidates:
                condition_id = (entry['task'], entry['episode'], k, cf['kind'], cf['caption'])
                if condition_id in deduplicated:
                    continue
                deduplicated.add(condition_id)
                judged, endpoint, pair = support(step['frames'], cf['frames'], cf['kind'], objects)
                kind = 'true' if cf['kind'] == 'step' else cf['kind']
                label = labels.get((entry['task'], entry['episode'], k, kind, cf['caption']), 'missing')
                if cf['kind'] == 'motion':
                    label = 'motion_expert_not_measured'
                rows.append(dict(task=entry['task'], episode=entry['episode'], seed=entry['seed'], step=k,
                                 condition=cf['kind'], caption=cf['caption'], motion_pair=pair,
                                 selected_e0_caption=chosen.get(cf['kind']) == (cf['caption'], cf['frames']),
                                 predicate_supported=bool(judged), endpoint_supported=bool(endpoint),
                                 expert_outcome=label, frames=cf['frames']))
    return rows, dict(source=source, manifest=str(manifest), sha256=sha(manifest) if manifest.exists() else None,
                     observed_scenes=len(seen), expected_e0_scenes=plan['e0_scenes_per_model'])


def panels(row):
    if row['condition'] != 'motion':
        return [row['condition']]
    return ['motion', 'push' if row['motion_pair'] == 'grasp->push' else 'remaining_motion',
            'motion/' + row['motion_pair']]


def counts(rows):
    judged = [r for r in rows if r['predicate_supported']]
    selected = [r for r in rows if r['selected_e0_caption']]
    selected_judged = [r for r in selected if r['predicate_supported']]
    outcomes = collections.Counter(r['expert_outcome'] for r in judged)
    positive = [r for r in selected_judged if r['expert_outcome'] == 'followed']
    unknown = {'missing', 'unchecked', 'unsupported', 'error', 'motion_expert_not_measured'}
    scenes = { (r['task'], r['episode']) for r in selected_judged }
    return dict(candidate_conditions=len(rows), predicate_supported_candidates=len(judged),
                unsupported_candidates=len(rows)-len(judged), expert_followed_candidates=outcomes['followed'],
                expert_unknown_candidates=sum(outcomes[k] for k in unknown),
                expert_outcomes_among_supported_candidates=dict(outcomes),
                selected_conditions=len(selected), selected_predicate_supported=len(selected_judged),
                selected_expert_followed=len(positive),
                selected_expert_unknown=sum(r['expert_outcome'] in unknown for r in selected_judged),
                selected_expert_attempt_not_followed=sum(r['expert_outcome'] in ('not_followed', 'plan_failed', 'precondition') for r in selected_judged),
                selected_endpoint_supported=sum(r['endpoint_supported'] for r in selected),
                selected_endpoint_expert_followed=sum(r['endpoint_supported'] and r['expert_outcome']=='followed' for r in selected),
                unique_selected_scenes=len(scenes),
                unique_expert_followed_scenes=len({(r['task'], r['episode']) for r in positive}),
                descriptive_only_small_support=len(selected_judged)<30 or len(scenes)<30,
                pre_rollout_support_only=True)


def build_support(scene_root, cf_root, plan=None):
    plan = plan or read(HERE / 'EVAL_PLAN.json')
    labels, sources = expert_labels(cf_root)
    rows, manifest = enumerate_conditions(scene_root, labels, plan)
    by_task, by_group = {}, {}
    defs = {'intended_cf_train_tasks16': plan['cf_train_tasks16'], 'cf_unseen_tasks8': plan['cf_unseen_tasks8'],
            'old_models_common_cf_unseen16': exposure_manifest(plan)['common_old_model_cf_unseen16']}
    for task in plan['cf_train_tasks16'] + plan['cf_unseen_tasks8']:
        tr = [r for r in rows if r['task'] == task]
        keys = sorted({'step','arm','object','push','remaining_motion','motion'} | {p for r in tr for p in panels(r)})
        by_task[task] = {panel: counts([r for r in tr if panel in panels(r)]) for panel in keys}
    for group, tasks in defs.items():
        gr = [r for r in rows if r['task'] in tasks]
        keys = sorted({'step','arm','object','push','remaining_motion','motion'} | {p for r in gr for p in panels(r)})
        by_group[group] = {panel: counts([r for r in gr if panel in panels(r)]) for panel in keys}
    return dict(schema_version=1, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                status='PRE_ROLLOUT_SUPPORT_NOT_BEHAVIOR', scene_source=manifest, expert_sources=sources,
                groups=by_group, tasks=by_task, rows=rows,
                definition='Candidate=unique task/episode/step/kind/caption. Selected=exact existing step_eval RNG choice, once, not once per model/noise.',
                uncertainty_unit='task/episode scene; multiple conditions and noise repetitions are clustered, not independent.',
                caveats=['This inventory does not replace post-rollout eligibility: remove trivial starts and empty/missing traces in E0 v1.1.',
                         'followed is demonstrated expert feasibility. plan_failed/not_followed do not establish physical impossibility.',
                         'motion expert feasibility was not collected and stays UNKNOWN; no feasible-motion subset is fabricated.',
                         'Object approach and endpoint availability differ; endpoint_supported fields expose this.',
                         'Panels with fewer than 30 supported unique conditions or independent scenes are descriptive only; execution continues.'])


def format_support(report):
    lines = ['# E0 support coverage', '', report['definition'], '',
             f'Observed expert scenes: {report["scene_source"]["observed_scenes"]}/{report["scene_source"]["expected_e0_scenes"]}.', '',
             '| Task/group | Panel | Judged candidates | Selected judged | Expert followed (selected) | Expert unknown (selected) | Scenes |',
             '|---|---|---:|---:|---:|---:|---:|']
    for scope in ('groups','tasks'):
        for name, panels_ in report[scope].items():
            for panel, c in panels_.items():
                lines.append(f'| {name} | {panel} | {c["predicate_supported_candidates"]} | {c["selected_predicate_supported"]} | {c["selected_expert_followed"]} | {c["selected_expert_unknown"]} | {c["unique_selected_scenes"]} |')
    lines += ['', *('- '+c for c in report['caveats'])]
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene-root', type=Path, required=True)
    parser.add_argument('--cf-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = build_support(args.scene_root.resolve(), args.cf_root.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'SUPPORT.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False); f.write('\n')
    with (args.output / 'SUPPORT.md').open('x') as f:
        f.write(format_support(report))
    print(json.dumps(dict(report=str(args.output / 'SUPPORT.json'), scenes=report['scene_source']['observed_scenes'], gpu_used=False)))


if __name__ == '__main__':
    main()
