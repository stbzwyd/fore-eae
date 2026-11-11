"""One final held8 report after the approved added8/core development decision.

No training, held-out selection, or edits to the original 51-job manifest.
Run this CPU watcher in the robotwin-sim environment (NumPy is required only
once all development results have completed).
"""
import argparse
import concurrent.futures
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

E = Path(__file__).resolve().parents[2]
W = E / 'validation/ioq_20261109'
F = W / 'final_20261110'
IOQ = 'ioq_20261109_bn32_s42'
MARKER = 'claude-h202-fill-20261110'
PY = '/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError('Refusing to change final-report evidence: ' + str(path))
    else:
        temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
        with temporary.open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
        try:
            os.link(temporary, path)  # Atomic publication without replacing prior evidence.
        except FileExistsError:
            if read(path) != value:
                raise ValueError('Concurrent frozen evidence differs: ' + str(path))
        finally:
            temporary.unlink()


def requirements():
    manifest = read(W / 'MANIFEST.json')
    jobs = [j for j in manifest['jobs']
            if (j['panel'] == 'added8' and j['model'] in ('bn9000', IOQ))
            or (j['panel'] == 'core160' and j['model'] == IOQ)]
    if len(jobs) != 33:
        raise ValueError('Expected 32 paired added8 jobs and IOQ core160')
    waiting = []
    for job in jobs:
        summary = read(job['summary'])
        expected = 160 if job['panel'] == 'core160' else 20
        if not (summary.get('valid_complete', summary.get('complete', False))
                and summary.get('episodes') == summary.get('expected') == expected):
            waiting.append(job['name'])
    return jobs, waiting


def decide(repeats, core):
    """The two registered noise repeats are aggregated, never cherry-picked."""
    if sorted(r['replicate'] for r in repeats) != [0, 1]:
        raise ValueError('Both frozen added8 repeats are required')
    differences = {}
    for label in ('arm', 'grasp_push'):
        panels = [r['panels'][label] for r in repeats]
        if not all(p.get('status') == 'COMPLETE' and p.get('n', 0) > 0 for p in panels):
            differences[label] = None
            continue
        denominator = sum(p['n'] for p in panels)
        differences[label] = sum(p['successes'][IOQ] - p['successes']['bn9000']
                                 for p in panels) / denominator
    if not (core.get('valid_complete', core.get('complete', False))
            and core.get('episodes') == core.get('expected') == 160):
        raise ValueError('Complete core160 is required')
    positive = any(value is not None and value > 0 for value in differences.values())
    passed = positive and core['successes'] >= 120
    return dict(status='ADVANCE_FINAL_HELD8' if passed else 'NO_ADVANCE',
                pooled_paired_delta=differences, core_successes=core['successes'], core_n=160,
                rule='(paired arm delta > 0 OR paired grasp->push delta > 0) AND core successes >= 120/160',
                aggregation='Pool paired eligible rows from registered noise repeats 0 and 1; not training seeds',
                no_added_significance_or_minimum_effect_gate=True,
                held8_noise_repeats=[0, 1], final_report_count=1,
                authorization=MARKER, model=IOQ,
                checkpoint=str(E / 'checkpoints/pi05_aloha_full_base' / IOQ / '9000'))


def evaluate_added8(jobs):
    spec = importlib.util.spec_from_file_location('ioq_final_frozen_report', E / 'eval/unseen_e0_20261106/report.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.W = E / 'validation/added8_e0_20261106'
    tasks = read(E / 'validation/scaleup_20261104/EVAL_PLAN.json')['cf_train_tasks16'][8:]
    thresholds = module.calibration(tasks)
    p90 = {t: v['p90'] for t, v in thresholds['tasks'].items()}
    expert = {}
    for task in tasks:
        expert_files = list((module.W / 'feasibility' / task).glob('*/episode*/result.json'))
        if len(expert_files) != 20:
            raise ValueError('Incomplete frozen feasibility evidence: ' + task)
        for path in expert_files:
            result = read(path)
            for row in result.get('rows', []):
                if row['kind'] in ('arm', 'object'):
                    expert[result['task'], result['episode'], row['step'], row['caption']] = module.cf_expert_report.outcome(row)

    entries = []
    for job in jobs:
        if job['panel'] == 'added8':
            descriptor = read(job['descriptor'])
            entries.append((job, descriptor))

    def load(entry):
        job, descriptor = entry
        root = Path(job['summary']).parent
        if len(list(root.glob('*/episode*/result.json'))) != 20:
            raise ValueError('Complete summary lacks 20 raw scene records: ' + job['name'])
        rows, diagnostics = module.e.load(str(root), expert, p90)
        if diagnostics['missing_npz'] or diagnostics['empty_traces']:
            raise ValueError('Incomplete trajectory evidence: ' + job['name'])
        return (job['model'], descriptor['tasks'][0], descriptor['replicate']), (rows, diagnostics)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        loaded = dict(pool.map(load, entries))
    names = ['bn9000', IOQ]
    reports = []
    for rep in (0, 1):
        arms, diagnostics = [], []
        for name in names:
            rows, ds = {}, []
            for task in tasks:
                rr, dg = loaded[name, task, rep]
                rows.update(rr)
                ds.append(dg)
            arms.append(rows)
            diagnostics.append(dict(task_diagnostics=ds))
        if set(arms[0]) != set(arms[1]):
            raise ValueError('Paired raw rollout row coverage differs')
        full = module.e.build_report(names, arms, diagnostics, thresholds, False)
        if full['paired_caption_or_frames_mismatches']:
            raise ValueError('Paired instruction or frame mismatch')
        panels = {label: module.six.named_stats(full['cells'].get(cell), names)
                  for label, cell in module.six.FIELDS.items()}
        reports.append(dict(replicate=rep, status='COMPLETE', tasks=tasks, scenes=160,
                            panels=panels, diagnostics=diagnostics,
                            protocol='Frozen e0_v11 expert-feasible/nontrivial paired rows',
                            independent_noise_not_training_seed=True))
    return reports


def build_final_jobs(decision, decision_sha):
    if read(F / 'RETIREMENT.json').get('status') == 'RETIRED_BY_USER':
        raise ValueError('IOQ held8 expansion was retired by the user')
    if decision.get('status') != 'ADVANCE_FINAL_HELD8':
        raise ValueError('Only an approved positive development decision can build held8 jobs')
    registry = read(W / 'MANIFEST.json')
    model = registry['models'][IOQ]
    held = read(E / 'validation/scaleup_20261104/EVAL_PLAN.json')['cf_unseen_tasks8']
    jobs, descriptors = [], {}
    for task in held:
        for rep in (0, 1):
            template = E / 'validation/unseen_e0_20261106/descriptors' / f'unseen1106_P_{task}_r{rep}.json'
            descriptor = copy.deepcopy(read(template))
            if not descriptor:
                raise ValueError('Missing frozen held8 descriptor: ' + str(template))
            name = f'ioq1110_final_{IOQ}__held8_{task}_r{rep}'
            path = F / 'descriptors' / (name + '.json')
            descriptor.update(model)
            descriptor.update(name=name, case=IOQ, model_group='IOQ_COMPARISON', training_seed=42,
                out=str(W / 'results' / IOQ / name), batch_id='ioq_final_20261110_held8_frozen_a100',
                machine='a100_cluster', ioq_panel='held8', coverage_group='IOQ', coverage_panel='held8',
                held8_locked=False, final_report_only=True, replicate=rep,
                total_training_updates=10000, stage_training_updates=9000,
                port_base=59000 + len(jobs)*40, gpu_count=1, gpus_per_job=1, sims_per_gpu=1, max_retries=0,
                purpose='Single final held-out report after approved complete added8/core decision; no tuning',
                final_decision_receipt=str(F / 'DECISION.json'), final_decision_sha256=decision_sha,
                template_source=str(template), template_sha256=sha(template), authorization=MARKER)
            for key in ('checkpoint_evidence', 'source_original_job', 'reference_P', 'requires', 'gpu'):
                descriptor.pop(key, None)
            descriptors[path] = descriptor
            jobs.append(dict(name=name, model=IOQ, group='IOQ', panel='held8', kind='e0',
                purpose=descriptor['purpose'], final_report_only=True, priority=[0, len(jobs)],
                descriptor=str(path), checkpoint=descriptor['checkpoint'], requires_verified_return=True,
                verified_receipt=str(E / 'transfers/coverage_return_20261109/jobs' / IOQ / 'VERIFIED.json'),
                summary=str(Path(descriptor['out']) / 'summary.json'),
                command=[PY, '-B', '-u', str(E / 'eval/ioq_20261109/launch_job.py'), '--job', str(path), '--gpu', '{gpu}']))
    return jobs, descriptors


def validate_final_job(job):
    if read(F / 'RETIREMENT.json').get('status') == 'RETIRED_BY_USER':
        raise ValueError('IOQ held8 expansion was retired by the user')
    receipt = F / 'DECISION.json'
    decision = read(receipt)
    if not (job.get('final_report_only') and not job.get('held8_locked')
            and job.get('authorization') == MARKER
            and job.get('final_decision_receipt') == str(receipt)
            and decision.get('status') == 'ADVANCE_FINAL_HELD8'
            and decision.get('checkpoint') == job.get('checkpoint')
            and job.get('final_decision_sha256') == sha(receipt)):
        raise ValueError('Held8 requires this exact frozen final decision and checkpoint')
    manifest = read(F / 'FINAL_MANIFEST.json')
    if job['name'] not in [j['name'] for j in manifest.get('jobs', [])]:
        raise ValueError('Held8 job is not in the single final manifest')


def once():
    if read(F / 'RETIREMENT.json').get('status') == 'RETIRED_BY_USER':
        print(json.dumps(dict(status='RETIRED_BY_USER', held8_jobs=0)), flush=True)
        return 'RETIRED_BY_USER'
    F.mkdir(parents=True, exist_ok=True)
    with (F / 'gate.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 'OTHER_CPU_GATE_ACTIVE'
        decision = read(F / 'DECISION.json')
        if not decision:
            jobs, waiting = requirements()
            if waiting:
                print(json.dumps(dict(status='WAIT_COMPLETE_DEVELOPMENT', missing=len(waiting))), flush=True)
                return 'WAIT'
            reports = evaluate_added8(jobs)
            core_job = next(j for j in jobs if j['panel'] == 'core160')
            decision = decide(reports, read(core_job['summary']))
            decision.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            source_summary_sha256={j['summary']: sha(j['summary']) for j in jobs})
            for report in reports:
                frozen(F / f'ADDED8_PAIRED_R{report["replicate"]}.json', report)
            frozen(F / 'DECISION.json', decision)
        if decision['status'] == 'ADVANCE_FINAL_HELD8':
            jobs, descriptors = build_final_jobs(decision, sha(F / 'DECISION.json'))
            for path, descriptor in descriptors.items():
                frozen(path, descriptor)
            frozen(F / 'FINAL_MANIFEST.json', dict(authorization=MARKER, decision=str(F / 'DECISION.json'),
                decision_sha256=sha(F / 'DECISION.json'), jobs=jobs, count=16,
                noise_repeats=[0, 1], final_report_count=1, immutable_original_manifest=True))
        print(json.dumps(dict(status=decision['status'], held8_jobs=16 if decision['status']=='ADVANCE_FINAL_HELD8' else 0)), flush=True)
        return decision['status']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    while True:
        try:
            status = once()
        except Exception as exc:
            F.mkdir(parents=True, exist_ok=True)
            error = F / ('ERROR_' + str(time.time_ns()) + '.json')
            error.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                status='WAIT_TECHNICAL_EVIDENCE', error=repr(exc)), indent=2) + '\n')
            raise
        if not args.run or status in ('ADVANCE_FINAL_HELD8', 'NO_ADVANCE', 'RETIRED_BY_USER'):
            break
        time.sleep(60)
