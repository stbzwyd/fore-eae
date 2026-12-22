"""Read-only CPU implementation of the PCC v2 preregistration (2026-10-25 05:00Z).

Missing inputs and --plan need only the Python standard library. No evaluation,
training, JAX, or legacy g4_decide gates are invoked. All artifacts are new files
under validation/pcc_confirm_20261026/<UTC timestamp>/.
"""
import argparse
import datetime
from fractions import Fraction
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
OUTPUT = RUN / 'validation' / 'pcc_confirm_20261026'
PROTOCOL = RUN / 'docs' / 'G4_PROGRESS.md'
SECTION = '### 2. 预登记 PCC 判据 v2'
SECTION_SHA256 = 'cb901dea287f356315be13821b3efaac6f9006d995c451d8a530a28b6ba79e18'
RUNS = {
    'baseline_s42': 'e0h20_s3v2_dev8',
    'candidate_s42': 'e0_g4v2pccns03s42_dev8',
    'baseline_s43': 'e0_g4v2s43_dev8',
    'candidate_s43': 'e0_g4v2pccns03s43_dev8',
}
EXPERIMENTS = dict(baseline_s42='s3B_ep0_29_5k_g8', baseline_s43='g4_v2_s43',
                   candidate_s42='g4_v2pcc_ns03_s42', candidate_s43='g4_v2pcc_ns03_s43')
DEV8 = ('beat_block_hammer', 'blocks_ranking_size', 'click_alarmclock',
        'click_bell', 'handover_block', 'move_can_pot',
        'move_pillbottle_pad', 'move_stapler_pad')
SCENES = {(task, episode) for task in DEV8 for episode in range(20)}
EXPERT = 's3_cf_official_dev8'
METRIC = 'motion/judged_follow'
EXPECTED_ROWS = 290
BOOTSTRAPS, RNG_SEED = 10000, 0
MEI = Fraction(1, 20)
HELPERS = ('e0_v11.py', 's3_e0_compare.py', 's3_motion_follow.py',
           's3_object_audit.py', 'step_e0_report.py', 'cf_expert_report.py',
           'cf_expert.py', 'eae_launch.py', 'eae_run.py',
           'step_annotate.py', 'step_captions.py')
SCOPE = ('Inference is conditional on the two trained seeds (42, 43) and the '
         'fixed eight dev tasks; this is not an estimate of population seed '
         'variance. Independent official ep20-39 evaluation is the registered '
         'follow-up for statistical INCONCLUSIVE, not for missing data.')


class WaitingData(Exception):
    pass


class ProtocolReview(Exception):
    pass


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(), parse_constant=lambda s: _bad(s))
        if not isinstance(value, dict):
            raise ValueError('expected JSON object')
        return value
    except (OSError, ValueError) as error:
        raise WaitingData(f'unreadable/incomplete JSON: {path}: {error}') from error


def _bad(value):
    raise ValueError(f'non-finite JSON value: {value}')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key_sha(keys):
    return hashlib.sha256(json.dumps(sorted(keys), separators=(',', ':')).encode()).hexdigest()


def validate_spec(spec, role):
    expected = dict(name=RUNS[role], worker='step_eval.py', arm='step', execute=25, variant='check')
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ProtocolReview(f'{role}: spec name/worker/arm/execute/variant mismatch')
    if (spec.get('replicate', 0) != 0 or spec.get('episodes') != list(range(20)) or
            len(spec.get('tasks', [])) != 8 or set(spec.get('tasks', [])) != set(DEV8)):
        raise ProtocolReview(f'{role}: spec differs from official dev8 ep0-19 / replicate0')
    if any(key in spec for key in ('candidates', 'select', 'conditions', 'budget_min', 'scene_panel', 'max_steps')):
        raise ProtocolReview(f'{role}: non-default evaluation override in spec')
    checkpoint = Path(spec.get('checkpoint', ''))
    if checkpoint.name != '5000' or checkpoint.parent.name != EXPERIMENTS[role]:
        raise ProtocolReview(f'{role}: checkpoint experiment/step mismatch')
    return dict(checkpoint_in_spec=str(checkpoint), experiment=EXPERIMENTS[role],
                checkpoint_step=5000, binding='saved evaluation spec; no checkpoint weights are loaded')


def preflight(results_root):
    """Check scene completion before importing NumPy or the offline helpers."""
    results_root = Path(results_root)
    inventory, problems, raw_paths = {}, [], set()
    for role, name in RUNS.items():
        root = results_root / name
        seen, records, errors = set(), 0, []
        for path in sorted(root.glob('*/episode*/result.json')):
            raw_paths.add(path)
            try:
                result = read_json(path)
                scene = (result['task'], result['episode'])
                if scene not in SCENES or scene in seen:
                    raise ProtocolReview(f'{name}: unexpected/duplicate scene {scene}')
                if path.parent.name != f'episode{scene[1]:03d}' or path.parent.parent.name != scene[0]:
                    raise ProtocolReview(f'{name}: scene/path identity mismatch: {path}')
                seen.add(scene)
                rows = result.get('rollouts', [])
                if not result.get('skipped') and not rows:
                    errors.append(f'{scene}: no rollouts')
                for row in rows:
                    trace = path.parent / f"step{row['step']}_{row['condition']}.npz"
                    if not trace.is_file():
                        errors.append(f'missing trace: {trace}')
                    else:
                        raw_paths.add(trace)
                records += len(rows)
            except WaitingData as error:
                errors.append(str(error))
            except (KeyError, TypeError) as error:
                errors.append(f'incomplete scene schema: {path}: {error}')
        missing = sorted(SCENES - seen)
        inventory[role] = dict(name=name, result_scenes=len(seen), expected_scenes=160,
                               missing_scenes=missing, rollouts=records, errors=errors)
        for filename in ('spec.json', 'summary.json'):
            metadata = root / filename
            if not metadata.is_file():
                problems.append(f'{role}: missing {filename}')
                continue
            raw_paths.add(metadata)
            try:
                value = read_json(metadata)
                if filename == 'spec.json':
                    inventory[role]['source_binding'] = validate_spec(value, role)
                elif (value.get('complete') is not True or value.get('episodes') != 160 or
                      value.get('expected') != 160):
                    problems.append(f'{role}: summary does not confirm complete 160-scene output')
                elif value.get('name') != name:
                    raise ProtocolReview(f'{role}: summary run name mismatch')
            except WaitingData as error:
                problems.append(str(error))
        receipts = sorted((RUN / 'launch_receipts').glob(f'*{EXPERIMENTS[role]}*.json'))
        raw_paths.update(receipts)
        inventory[role]['training_receipts_available'] = [str(p) for p in receipts]
        if missing or errors:
            problems.append(f'{role}: {len(seen)}/160 scenes; {len(errors)} incomplete inputs')
    # Existing frozen metadata is required; calibration() must never create a cache here.
    calibration = results_root / 'e0_v11' / 'b0_grasp_p90.json'
    expert_paths = sorted((results_root / EXPERT).glob('*/episode*/result.json'))
    if not calibration.is_file():
        problems.append(f'missing frozen calibration: {calibration}')
    else:
        raw_paths.add(calibration)
    expert_seen = set()
    for path in expert_paths:
        try:
            result = read_json(path)
            scene = (result['task'], result['episode'])
            if scene in expert_seen or scene not in SCENES:
                raise ProtocolReview(f'expert metadata unexpected/duplicate scene: {scene}')
            expert_seen.add(scene)
        except (WaitingData, KeyError, TypeError) as error:
            problems.append(f'incomplete expert metadata: {path}: {error}')
    if expert_seen != SCENES:
        problems.append(f'expert metadata: {len(expert_seen)}/160 expected scene identities')
    raw_paths.update(expert_paths)
    return inventory, problems, sorted(raw_paths)


def eligible_keys(arm):
    return {key for key, rec in arm.items()
            if key[3] == 'motion' and not rec['trivial'] and rec['motion_follow'] is not None}


def validate_panel(arms, expected_rows=EXPECTED_ROWS):
    """Freeze baseline eligibility, and refuse candidate-driven denominator changes."""
    if set(arms) != set(RUNS):
        raise ProtocolReview('the four preregistered roles are required')
    first = arms['baseline_s42']
    if not first:
        raise ProtocolReview('empty baseline panel')
    all_keys = set(first)
    for role, arm in arms.items():
        if set(arm) != all_keys:
            raise ProtocolReview(f'{role}: common row keyset mismatch (no silent intersection)')
        for key in sorted(all_keys):
            identity = lambda rec: (rec['row']['instruction'], rec['row']['frames'],
                                    rec['row'].get('instruction_frames'))
            if identity(arm[key]) != identity(first[key]):
                raise ProtocolReview(f'{role}: caption/frames mismatch at {key}')
    frozen = eligible_keys(first)
    if not frozen or len(frozen) != expected_rows:
        raise ProtocolReview(f'frozen baseline has {len(frozen)} judged rows; expected {expected_rows}')
    for role, arm in arms.items():
        candidate = eligible_keys(arm)
        if candidate != frozen:
            raise ProtocolReview(f'{role}: frozen baseline eligibility mismatch: '
                                 f'{len(frozen - candidate)} lost, {len(candidate - frozen)} added')
        for key in frozen:
            if type(arm[key]['motion_follow']) is not bool:
                raise ProtocolReview(f'{role}: non-binary/unknown motion label at {key}')
    # Reproduce default v11: any-model trivial exclusion, then any-model unknown exclusion.
    trivial = {k for k in all_keys if any(arm[k]['trivial'] for arm in arms.values())}
    motion = {k for k in all_keys - trivial if k[3] == 'motion'}
    unknown = {k for k in motion if any(arm[k]['motion_follow'] is None for arm in arms.values())}
    if motion - unknown != frozen:
        raise ProtocolReview('default v11 shared eligibility differs from frozen baseline')
    return sorted(frozen), dict(frozen_key_sha256=key_sha(frozen), judged_rows=len(frozen),
                                common_rows=len(all_keys), excluded_trivial=len(trivial),
                                motion_unknown=len(unknown), eligible_keys=sorted(frozen),
                                excluded_trivial_keys=sorted(trivial), unknown_keys=sorted(unknown))


def gate(delta_s42, delta_s43, ci95):
    """Strict CI boundaries; exact rational point effects avoid 5pp subtraction error."""
    lo, hi = ci95
    if not all(math.isfinite(float(x)) for x in (delta_s42, delta_s43, lo, hi)) or lo > hi:
        raise ProtocolReview('invalid gate inputs')
    if lo > 0 and delta_s42 >= MEI and delta_s43 >= MEI:
        return 'POSITIVE'
    if hi < float(MEI):
        return 'NEGATIVE'
    return 'INCONCLUSIVE'


def cluster_statistics(keys, values, samples=BOOTSTRAPS, rng_seed=RNG_SEED):
    """Row-weighted v11 metric; task-stratified paired scene bootstrap.

    values columns: baseline42, candidate42, baseline43, candidate43.
    Every row belonging to a drawn scene stays together. One draw matrix feeds
    all four columns, so both seeds share scene multiplicities exactly.
    """
    import numpy as np

    values = np.asarray(values)
    if not keys or values.shape != (len(keys), 4) or not np.isin(values, [0, 1]).all():
        raise ProtocolReview('expected nonempty paired binary rows with four columns')
    if samples < 1:
        raise ProtocolReview('bootstrap sample count must be positive')
    scenes = sorted({tuple(k[:2]) for k in keys})
    scene_index = {scene: i for i, scene in enumerate(scenes)}
    counts = np.zeros(len(scenes), dtype=np.int64)
    sums = np.zeros((len(scenes), 4), dtype=np.int64)
    for key, row in zip(keys, values):
        index = scene_index[tuple(key[:2])]
        counts[index] += 1
        sums[index] += row.astype(np.int64)
    rng = np.random.default_rng(rng_seed)
    boot_counts = np.zeros(samples, dtype=np.int64)
    boot_sums = np.zeros((samples, 4), dtype=np.int64)
    strata = {}
    draw_digest = hashlib.sha256()
    for task in sorted({scene[0] for scene in scenes}):
        indices = np.asarray([i for i, scene in enumerate(scenes) if scene[0] == task])
        draws = indices[rng.integers(len(indices), size=(samples, len(indices)))]
        boot_counts += counts[draws].sum(axis=1)
        boot_sums += sums[draws].sum(axis=1)
        draw_digest.update(task.encode() + b'\0' + draws.astype('<i8').tobytes())
        strata[task] = dict(scenes=len(indices), rows=int(counts[indices].sum()))
    boot_seed = np.column_stack((boot_sums[:, 1] - boot_sums[:, 0],
                                 boot_sums[:, 3] - boot_sums[:, 2])) / boot_counts[:, None]
    # Add integer success differences before division. Averaging .15 and -.05
    # as floats can produce .049999999999999996 and incorrectly cross the MEI.
    pooled_boot = (boot_sums[:, 1] - boot_sums[:, 0] +
                   boot_sums[:, 3] - boot_sums[:, 2]) / (2 * boot_counts)
    ci = np.quantile(pooled_boot, [0.025, 0.975]).tolist()
    totals = values.astype(np.int64).sum(axis=0)
    exact_delta = [Fraction(int(totals[i + 1] - totals[i]), len(keys)) for i in (0, 2)]
    seed_ci = np.quantile(boot_seed, [0.025, 0.975], axis=0).T.tolist()
    return dict(status=gate(*exact_delta, ci), n_rows=len(keys), n_scenes=len(scenes),
                means=dict(zip(RUNS, (totals / len(keys)).tolist())),
                delta_s42=float(exact_delta[0]), delta_s43=float(exact_delta[1]),
                exact_delta_s42=str(exact_delta[0]), exact_delta_s43=str(exact_delta[1]),
                pooled_delta=float(sum(exact_delta) / 2), pooled_ci95=ci,
                seed_ci95=dict(zip(('42', '43'), seed_ci)),
                bootstrap=dict(samples=samples, rng_seed=rng_seed, unit=['task', 'episode'],
                               strata=strata, same_draws_across_seeds=True,
                               draw_sha256=draw_digest.hexdigest(), ci='percentile95',
                               numpy_version=np.__version__, quantile_method='linear',
                               weighting='rollout rows, as e0_v11; seed deltas averaged equally'))


def load_and_assess(results_root):
    """Use existing metric/expert code unchanged; never invoke legacy paired_stats."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    e0 = importlib.import_module('e0_v11')
    calibration_path = results_root / 'e0_v11' / 'b0_grasp_p90.json'
    calibration = read_json(calibration_path)
    if (calibration.get('source') != e0.BASELINE or
            calibration.get('definition') != 'successful_single_frame_step_grasp_min_distance_p90'):
        raise ProtocolReview('incompatible frozen B0 calibration')
    calibration_payload = {k: v for k, v in calibration.items() if k != 'calibration_sha256'}
    if hashlib.sha256(json.dumps(calibration_payload, sort_keys=True).encode()).hexdigest() != calibration.get('calibration_sha256'):
        raise ProtocolReview('frozen calibration content/hash mismatch')
    p90 = {task: value['p90'] for task, value in calibration['tasks'].items()}
    expert = e0.expert_outcomes([str((results_root / EXPERT).resolve())])
    arms, diagnostics = {}, {}
    for role, name in RUNS.items():
        try:
            arms[role], diagnostics[role] = e0.load(str((results_root / name).resolve()), expert, p90)
        except ValueError as error:
            if str(error).startswith('duplicate key'):
                raise ProtocolReview(f'{role}: {error}') from error
            raise WaitingData(f'{role}: unavailable/incomplete rollout: {error}') from error
        except (KeyError, IndexError, OSError) as error:
            raise WaitingData(f'{role}: unavailable/incomplete rollout: {error}') from error
        if diagnostics[role]['missing_npz'] or diagnostics[role]['empty_traces']:
            raise WaitingData(f'{role}: missing or empty saved traces')
    keys, eligibility = validate_panel(arms)
    stats = cluster_statistics(keys, [[arms[role][key]['motion_follow'] for role in RUNS] for key in keys])
    return dict(statistics=stats, eligibility=eligibility, diagnostics=diagnostics,
                calibration_sha256=calibration['calibration_sha256'])


def source_provenance(raw_paths, preregistration_file=None):
    protocol_path = Path(preregistration_file) if preregistration_file else PROTOCOL
    try:
        text = protocol_path.read_text()
        section = text[text.index(SECTION):].split('\n### 3.', 1)[0]
    except (OSError, ValueError) as error:
        raise ProtocolReview(f'missing preregistration section: {protocol_path}') from error
    section_sha = hashlib.sha256(section.encode()).hexdigest()
    if section_sha != SECTION_SHA256:
        raise ProtocolReview(f'preregistration section SHA mismatch: {protocol_path}')
    paths = set(raw_paths) | {Path(__file__).resolve(), protocol_path}
    paths.update(HERE / name for name in HELPERS)
    paths.update((HERE / 'scene_panels' / 'official_dev8').glob('*.json'))
    paths.add(HERE / 'dev_8.txt')
    files = {str(p.resolve()): dict(bytes=p.stat().st_size, sha256=sha256(p))
             for p in sorted(paths) if p.is_file()}
    # G4_PROGRESS is an append-only live log: unrelated later sections must not
    # invalidate a check. Its observed whole-file SHA is recorded, but stability
    # is bound to the exact preregistration section instead.
    stable_files = {path: value for path, value in files.items() if path != str(protocol_path.resolve())}
    return dict(files=files, manifest_sha256=hashlib.sha256(
        json.dumps(dict(files=stable_files, preregistration_section_sha256=section_sha), sort_keys=True).encode()).hexdigest(),
        preregistration_section=section,
        preregistration_file=str(protocol_path.resolve()),
        preregistration_section_sha256=section_sha)


def report_base():
    return dict(schema_version=1, protocol='PCC confirm v2 preregistered 2026-10-25 05:00Z',
                metric=METRIC, runs=RUNS, expected_judged_rows=EXPECTED_ROWS,
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                scope=SCOPE, gate=dict(mei=0.05,
                positive='pooled CI lower > 0 AND delta_s42 >= .05 AND delta_s43 >= .05',
                negative='pooled CI upper < .05', otherwise='INCONCLUSIVE'),
                original_object_gate='Report-only: 8/90 required but maximum gain is 7/90; unattainable.',
                secondary_metrics='Not implemented here; never substitute for the primary gate.')


def assess(results_root, preregistration_file=None):
    report = report_base()
    inventory, problems, raw_paths = preflight(results_root)
    report['inputs'] = inventory
    before = source_provenance(raw_paths, preregistration_file)
    if problems:
        report.update(status='WAITING_DATA', reasons=problems)
    else:
        try:
            report.update(load_and_assess(Path(results_root)))
            report['status'] = report['statistics']['status']
        except WaitingData as error:
            report.update(status='WAITING_DATA', reasons=[str(error)])
        except ProtocolReview as error:
            report.update(status='WAIT_PROTOCOL_REVIEW', reasons=[str(error)])
    after = source_provenance(raw_paths, preregistration_file)
    if before['manifest_sha256'] != after['manifest_sha256']:
        report.pop('statistics', None)
        report.update(status='WAIT_PROTOCOL_REVIEW', reasons=['input/helper provenance changed during check'])
    report['provenance'] = before
    report['provenance']['stable_during_check'] = before['manifest_sha256'] == after['manifest_sha256']
    return report


def save_report(report, output_root=OUTPUT):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = output_root / stamp
    directory.mkdir(exist_ok=False)
    with (directory / 'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (directory / 'report.txt').open('x') as stream:
        stream.write(report['status'] + '\n' + '\n'.join(report.get('reasons', [])) + '\n' + SCOPE + '\n')
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=HERE / 'results')
    parser.add_argument('--preregistration-file', type=Path, help='immutable exact preregistration section copy')
    parser.add_argument('--plan', action='store_true', help='stdlib readiness/plan only; do not write artifacts')
    args = parser.parse_args(argv)
    try:
        if args.plan:
            inventory, problems, _ = preflight(args.results_root)
            # Keep console plans compact; complete missing-key inventories go in actual reports.
            inventory = {role: dict(name=item['name'], result_scenes=item['result_scenes'],
                                   expected_scenes=item['expected_scenes'],
                                   missing_scene_count=len(item['missing_scenes']),
                                   incomplete_input_count=len(item['errors']))
                         for role, item in inventory.items()}
            report = report_base()
            report.update(status='WAITING_DATA' if problems else 'READY_FOR_CPU_CHECK',
                          reasons=problems, inputs=inventory,
                          bootstrap=dict(samples=BOOTSTRAPS, rng_seed=RNG_SEED,
                                         task_stratified=True, same_draws_across_seeds=True))
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        report = assess(args.results_root, args.preregistration_file)
    except ProtocolReview as error:
        report = report_base()
        report.update(status='WAIT_PROTOCOL_REVIEW', reasons=[str(error)],
                      provenance=dict(checker_sha256=sha256(__file__),
                                      expected_preregistration_section_sha256=SECTION_SHA256))
    directory = save_report(report)
    print(report['status'])
    for reason in report.get('reasons', []):
        print(reason)
    print(f'artifacts: {directory}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
