"""Paired reports; duplicate model pairs share each resampled scene key."""
import hashlib
import importlib.util
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/core_mainrest480_20261112'
MODELS = ('B0', 'expanded_plain', 'expanded_bn', 'P9000', 'bn9000')
PAIRS = (('expanded_bn', 'expanded_plain'), ('bn9000', 'P9000'))
CORE = {
    'expanded_plain': E / 'validation/p_continue_20261107/results/expanded_plain_core/expandedplain_20261109_core_e1_r0/summary.json',
    'expanded_bn': E / 'validation/p_continue_20261107/results/expanded_core/expandedbn_20261108_core_e1_r0/summary.json',
    'P9000': E / 'validation/p_continue_20261107/results/core/pnext_20261107_9000_e1_r0/summary.json',
    'bn9000': E / 'validation/bn42_continue_20261106/eval_runtime/results/bnext_20261106_9000_e1_r0/summary.json',
}


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def ci_from_scenes(values):
    if not values:
        return None
    by_task = {t: [v for (task, ep), v in values.items() if task == t]
               for t in sorted({k[0] for k in values})}
    rng = random.Random(20261112)
    boots = sorted(100 * sum(sum(rng.choices(v, k=len(v))) for v in by_task.values()) / len(values)
                   for _ in range(5000))
    return [boots[125], boots[4874]]


def pair(a, b, keys):
    keys = sorted(keys)
    if not keys:
        return dict(n=0)
    diffs = {k: int(a[k]['success']) - int(b[k]['success']) for k in keys}
    for k in keys:
        assert a[k]['seed'] == b[k]['seed'], 'Unmatched scene seed'
    return dict(n=len(keys), a_successes=sum(a[k]['success'] for k in keys),
                b_successes=sum(b[k]['success'] for k in keys),
                wins=sum(v == 1 for v in diffs.values()), losses=sum(v == -1 for v in diffs.values()),
                ties=sum(v == 0 for v in diffs.values()), delta_pp=100 * sum(diffs.values()) / len(diffs),
                ci95_pp=ci_from_scenes(diffs), bootstrap='5000 paired resamples within fixed task')


def combined(data):
    keys = set.intersection(*(set(data[m]) for pair_names in PAIRS for m in pair_names))
    if not keys:
        return dict(unique_scenes=0, paired_observations=0)
    values = {}
    for k in sorted(keys):
        assert len({data[m][k]['seed'] for p in PAIRS for m in p}) == 1
        values[k] = sum(int(data[a][k]['success']) - int(data[b][k]['success']) for a, b in PAIRS) / 2
    return dict(unique_scenes=len(keys), paired_observations=2 * len(keys),
                delta_pp=100 * sum(values.values()) / len(values), ci95_pp=ci_from_scenes(values),
                bootstrap='5000 within-task scene resamples; both model-pair differences carried together for each sampled scene. This is not 960/1280 independent scenes.')


def append_final_ledger(report):
    """One terminal event/model; an immutable source survives interrupted retries."""
    receipt_path = W / 'LEDGER_FINAL_RECEIPT.json'
    if receipt_path.exists():
        return
    source_path = W / 'FINAL_REPORT_SNAPSHOT.json'
    if not source_path.exists():
        atomic(source_path, report)
    final = read(source_path)
    entry_path = W / ('LEDGER_COMPLETE.json' if final['complete'] else 'LEDGER_INCOMPLETE.json')
    if not entry_path.exists():
        entries = []
        for model in MODELS:
            n = final['completed'][model]
            successes = final['successes_on_own_completed'][model]
            entries.append(dict(evaluation_id='core_mainrest480_20261112__' + model,
                name=model + ' core main_rest ep40–99',
                status='COMPLETE' if n == 480 else 'INCOMPLETE_TECHNICAL', seed=42,
                observed_utc=final['utc'], eval_machine='a100-1/a100-2/a100-3 (task fixed host)',
                eval_batch='core_mainrest480_20261112',
                data_change='No new training. Frozen checkpoint; core8 new main_rest scenes, original execute25 protocol.',
                train_machine_batch='Existing closed_loop checkpoint; see MANIFEST/descriptors',
                eval_set_n=f'core8 main_rest ep40–99: {n}/480 complete',
                whole=f'Standard task successes {successes}/{n}; all completed scenes retained',
                verdict='Report independent main_rest paired differences and CIs; missing/technical failures are not scientific failures. Combined model pairs share each scene bootstrap draw.',
                sources=[str(source_path), str(W / 'MANIFEST.json')]))
        atomic(entry_path, dict(entries=entries))
    path = E / 'eval/results_ledger_20261030.py'
    spec = importlib.util.spec_from_file_location('mainrest_results_ledger', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.append(read(entry_path)['entries'])
    atomic(receipt_path, dict(utc=datetime.now(timezone.utc).isoformat(), source=str(source_path),
                             input=str(entry_path), result=result))


def collect():
    m = read(W / 'MANIFEST.json')
    tasks = list(m['task_hosts'])
    data = {model: {} for model in MODELS}
    sources = []
    progress = []
    for j in m['jobs']:
        d = read(j['descriptor'])
        # Core summaries contain totals only. Read their original per-scene
        # result files; no missing or incomplete row is treated as failure.
        summary = read(j['summary'])
        for result_path in Path(d['out']).glob(j['task'] + '/episode*/result.json'):
            row = read(result_path)
            if not row.get('complete'):
                continue
            assert row['execute'] == 25 and row['checkpoint'] == j['checkpoint']
            assert row['episode'] in d['episodes'] and row['task'] == j['task']
            data[j['model']][(row['task'], row['episode'])] = row
        count = sum(k[0] == j['task'] for k in data[j['model']])
        progress.append(dict(name=j['name'], model=j['model'], task=j['task'], completed=count,
                             expected=60, assigned_host=j['assigned_host']))
        sources.append(dict(path=j['summary'], complete=summary.get('complete', False), episodes=count))
    terminal = {j['name']: read(W / 'jobs' / j['name'] / 'TERMINAL.json') for j in m['jobs']}
    terminal_counts = dict(Counter(v.get('status', 'NOT_TERMINAL') for v in terminal.values()))
    expected = {(t, ep) for t in tasks for ep in range(40, 100)}
    common = set.intersection(*(set(data[m]) for m in MODELS))
    complete = common == expected
    comparisons = {}
    for a, b in PAIRS:
        keys = set(data[a]) & set(data[b])
        comparisons[a + '_minus_' + b] = pair(data[a], data[b], keys)
    bn_b0_keys = set(data['expanded_bn']) & set(data['B0'])
    comparisons['expanded_bn_minus_B0'] = pair(data['expanded_bn'], data['B0'], bn_b0_keys)
    pressure = {}
    for a, b in PAIRS:
        keys = {k for k in set(data[a]) & set(data[b]) if k[0] in ('click_bell', 'click_alarmclock')}
        pressure[a + '_minus_' + b] = pair(data[a], data[b], keys)
    extended = {model: dict(data[model]) for model in MODELS}
    for model, path in CORE.items():
        for result_path in path.parent.glob('*/episode*/result.json'):
            row = read(result_path)
            if row.get('complete') and row['task'] in tasks and row['episode'] in range(20, 40):
                extended[model][(row['task'], row['episode'])] = row
    all_terminal = all(v.get('status') in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for v in terminal.values())
    report = dict(utc=datetime.now(timezone.utc).isoformat(), complete=complete,
                  registered_episodes=2400, expected_per_model=480,
                  completed={model: len(rows) for model, rows in data.items()},
                  successes_on_own_completed={model: sum(r['success'] for r in rows.values()) for model, rows in data.items()},
                  five_model_common_scenes=len(common), terminal_counts=terminal_counts,
                  terminal_errors={k: v for k, v in terminal.items() if v.get('status') in ('FAILED', 'PAUSED_BY_USER')},
                  comparisons=comparisons, pressure_subset=pressure,
                  combined_main_rest=combined(data), combined_including_original_core=combined(extended),
                  progress=progress, source_summaries=sources,
                  original_core_sources={k: str(v) for k, v in CORE.items()},
                  scope='Frozen core8 main_rest ep40–99, execute25. All main_rest results retained. Original core160 is separately identified; original + new is an expanded estimate, not independent replication.')
    if complete:
        for source in sources:
            source['sha256'] = hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()
    atomic(W / 'REPORT.json', report)
    lines = ['# Core main_rest independent confirmation', '',
             f'Complete: {complete}; five-model shared scenes {len(common)}/480; registered 2400 model-scenes.', '',
             '| Model | Complete /480 | Successes on own completed |', '|---|---:|---:|']
    for model in MODELS:
        lines.append(f'| {model} | {len(data[model])} | {sum(r["success"] for r in data[model].values())} |')
    lines += ['', 'Partial totals have different denominators; use paired comparisons below.', '',
              '| Task | B0 | Expanded plain | Expanded bn | P9000 | bn9000 |', '|---|---:|---:|---:|---:|---:|']
    for task in tasks:
        values = []
        for model in MODELS:
            rows = [r for k, r in data[model].items() if k[0] == task]
            values.append(f'{sum(r["success"] for r in rows)}/{len(rows)}')
        lines.append('| ' + task + ' | ' + ' | '.join(values) + ' |')
    for title, value in [('Main-rest paired comparisons', comparisons), ('Bell/clock paired comparisons', pressure),
                         ('Two-pair aggregate (480 shared scenes when complete)', report['combined_main_rest']),
                         ('Including original core160 (640 shared scenes when complete)', report['combined_including_original_core'])]:
        lines += ['', title + ':', '```json', json.dumps(value, indent=2), '```']
    lines += ['', report['scope']]
    (W / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    if complete or all_terminal:
        path = W / 'FINAL_REPORT_READY.json'
        if not path.exists():
            atomic(path, dict(status='COMPLETE' if complete else 'FAILED_TERMINAL', utc=report['utc'],
                              report=str(W / 'REPORT.json'), completed=report['completed'],
                              automatic_chat_notification=False, automatic_git_push=False))
        atomic(W / 'PUBLISH_FILES.json', dict(status='READY_FOR_EXPLICIT_PUBLICATION', complete=complete,
               files=[dict(path=str(W / name), sha256=hashlib.sha256((W / name).read_bytes()).hexdigest()) for name in ('REPORT.json', 'REPORT.md')]))
        append_final_ledger(report)
    return report


if __name__ == '__main__':
    value = collect()
    print(json.dumps({k: value[k] for k in ('complete', 'completed', 'five_model_common_scenes')}))
