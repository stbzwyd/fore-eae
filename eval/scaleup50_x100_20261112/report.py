"""All 50 tasks retained; selection from first20 is frozen before final80."""
import argparse
import csv
import functools
import importlib.util
import json
import random
from collections import Counter
from datetime import datetime, timezone
from protocol import BASE, E, MODELS, W, atomic, freeze, immutable_descriptor, read, sha, summarize


@functools.lru_cache(maxsize=1024)
def distribution(n, wins, losses):
    """Exact empirical-bootstrap distribution of a task's sum of paired differences."""
    p = (losses / n, (n - wins - losses) / n, wins / n)
    values = {0: 1.0}
    for _ in range(n):
        nxt = {}
        for value, probability in values.items():
            for difference, weight in zip((-1, 0, 1), p):
                if weight:
                    nxt[value + difference] = nxt.get(value + difference, 0) + probability * weight
        values = nxt
    return tuple(values), tuple(values.values())


def ci(differences):
    if not differences:
        return None
    tasks = sorted({task for task, _ in differences})
    totals = [0] * 5000
    rng = random.Random(20261112)
    for task in tasks:
        values = [v for (name, _), v in differences.items() if name == task]
        outcomes, weights = distribution(len(values), values.count(1), values.count(-1))
        samples = rng.choices(outcomes, weights=weights, k=5000)
        totals = [a + b for a, b in zip(totals, samples)]
    totals.sort()
    return [100 * totals[125] / len(differences), 100 * totals[4874] / len(differences)]


def pair(a, b, keys):
    keys = sorted(set(keys) & set(a) & set(b))
    if not keys:
        return dict(n=0)
    differences = {}
    for key in keys:
        assert (a[key]['seed'], a[key]['language']) == (b[key]['seed'], b[key]['language'])
        differences[key] = int(a[key]['success']) - int(b[key]['success'])
    return dict(n=len(keys), a_successes=sum(a[k]['success'] for k in keys),
        b_successes=sum(b[k]['success'] for k in keys), wins=sum(x == 1 for x in differences.values()),
        losses=sum(x == -1 for x in differences.values()), ties=sum(x == 0 for x in differences.values()),
        delta_pp=100 * sum(differences.values()) / len(keys), ci95_pp=ci(differences),
        bootstrap='5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene')


def selection_from_first20(data, tasks):
    expected = {(task, ep) for task in tasks for ep in range(20)}
    if not all(expected <= set(data[model]) for model in MODELS):
        return read(W / 'SCREENING_SELECTION.json')
    ranks = []
    for task in tasks:
        keys = {(task, ep) for ep in range(20)}
        value = pair(data['expanded_bn'], data['expanded_plain'], keys)
        ranks.append(dict(task=task, net_wins=value['wins'] - value['losses'], **value))
    ranks.sort(key=lambda row: (-row['net_wins'], row['task']))
    top = [row['task'] for row in ranks if row['net_wins'] > 0][:5]
    source = [dict(model=model, **data[model][key]) for model in MODELS for key in sorted(expected)]
    freeze(W / 'FIRST20_PROVENANCE.json', dict(rows=source, unique_scene_model_keys=len(source),
        preserved_old_results=True, excluded_from_first20_selection='All episodes20–99'))
    value = dict(status='FROZEN_FROM_ALL_FIRST20', selection_episodes=list(range(20)),
        confirmation_episodes=list(range(20, 100)), selected_tasks=top,
        rule='Top5 positive bn-minus-plain first20 net wins; ties by task name; no replacement using final80',
        ranking_all50=ranks, first20_provenance_sha256=sha(W / 'FIRST20_PROVENANCE.json'),
        interpretation='Exploratory selection. Confirmation estimates use only final80. All50/full100 remains the primary complete table.')
    freeze(W / 'SCREENING_SELECTION.json', value)
    return value


def append_terminal_ledger(result):
    """The existing ledger preserves every completed or technically incomplete arm."""
    if (W / 'LEDGER_FINAL_RECEIPT.json').exists():
        return
    snapshot = W / 'FINAL_REPORT_SNAPSHOT.json'
    if not snapshot.exists():
        atomic(snapshot, result)
    final = read(snapshot)
    entries = []
    for model in MODELS:
        count = final['completed'][model]
        successes = final['successes_on_own_completed'][model]
        entries.append(dict(evaluation_id='scaleup50_x100_20261112__' + model,
            name=model + ' historical50 execute50 ×100',
            status='COMPLETE' if count == 5000 else 'INCOMPLETE_TECHNICAL', seed=42,
            observed_utc=final['utc'], eval_machine='Historical B0 or per-result A100 host; see provenance',
            eval_batch='scaleup50_x100_20261112 (old first20 explicitly reused)',
            data_change='No new training; same historical50×100 scene/text/noise, execute50/denoise10',
            train_machine_batch='Existing expanded s42/9000 or B0/30000; see MANIFEST and BASELINE_REUSE',
            eval_set_n=f'50 tasks: {count}/5000 complete',
            whole=f'{successes}/{count} on own completed scenes; pairwise table uses matched scenes',
            verdict='All50 retained, first20 task selection frozen, final80 separate. No technical missing row counted as failure.',
            sources=[str(snapshot), str(W / 'MANIFEST.json'), str(W / 'BASELINE_REUSE.json')]))
    path = W / 'LEDGER_TERMINAL_ENTRIES.json'
    if not path.exists():
        atomic(path, dict(entries=entries))
    spec = importlib.util.spec_from_file_location('hist100_ledger', E / 'eval/results_ledger_20261030.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    response = module.append(read(path)['entries'])
    atomic(W / 'LEDGER_FINAL_RECEIPT.json', dict(source=str(snapshot), input=str(path), result=response))


def collect():
    manifest = read(W / 'MANIFEST.json')
    contract = read(BASE / 'official_eval_contract.json')
    tasks = contract['terminal_tasks']
    data = {model: {} for model in MODELS}
    baseline = read(BASE / 'summary.json')
    assert sha(BASE / 'summary.json') == read(W / 'BASELINE_REUSE.json')['sha256']
    for row in baseline['rows']:
        key = row['task'], row['episode']
        scene = contract['panels'][row['task']]['scenes'][row['episode']]
        assert row['seed'] == scene['seed'] and key not in data['B0']
        data['B0'][key] = dict(row, language=scene['language'], path=row['result_path'],
                              provenance='Historical B0 summary plus original result_path',
                              source_summary_sha256=read(W / 'BASELINE_REUSE.json')['sha256'])
    progress = []
    for job in manifest['jobs']:
        if job['stage'] != 'first20':
            continue
        result = summarize(immutable_descriptor(job))
        progress.append(dict(name=job['name'], model=job['model'], task=job['task'], stage=job['stage'],
            episodes=result['episodes'], expected=result['expected'], assigned_host=job['assigned_host'],
            reused=result['reused_episodes']))
        for row in result['rows']:
            key = row['task'], row['episode']
            assert key not in data[job['model']], f'Duplicate scene/model key: {key}'
            data[job['model']][key] = row
    selection = selection_from_first20(data, tasks)
    if not selection:
        first20_terminals = [read(W / 'jobs' / j['name'] / 'TERMINAL.json').get('status')
                             for j in manifest['jobs'] if j['stage'] == 'first20']
        if first20_terminals and all(s in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for s in first20_terminals):
            selection = dict(status='UNAVAILABLE_FIRST20_TECHNICAL_GAP', selected_tasks=[],
                reason='First20 could not complete; no Top5 selected. Retain all final80 and overall results without selected-task claim.')
            freeze(W / 'SCREENING_SELECTION.json', selection)
    # This rule was frozen before launch: final80 cannot influence task selection.
    for job in manifest['jobs']:
        if job['stage'] != 'confirm80':
            continue
        if not selection:
            progress.append(dict(name=job['name'], model=job['model'], task=job['task'], stage=job['stage'],
                episodes=None, expected=80, assigned_host=job['assigned_host'],
                status='OUTCOMES_NOT_READ_UNTIL_FIRST20_SELECTION_FROZEN'))
            continue
        summary = summarize(immutable_descriptor(job))
        progress.append(dict(name=job['name'], model=job['model'], task=job['task'], stage=job['stage'],
            episodes=summary['episodes'], expected=80, assigned_host=job['assigned_host'], reused=0))
        for row in summary['rows']:
            key = row['task'], row['episode']
            assert key not in data[job['model']], f'Duplicate scene/model key: {key}'
            data[job['model']][key] = row
    groups = read(W / 'GROUPS.json')
    groups['all50'] = tasks
    if selection:
        groups['first20_selected_top5'] = selection['selected_tasks']
    parts = dict(first20=range(20), confirmation80=range(20, 100), complete100=range(100))
    comparisons, task_tables = {}, {}
    for part, episodes in parts.items():
        table = []
        for task in tasks:
            keys = {(task, ep) for ep in episodes}
            entry = dict(task=task, expected=len(episodes), models={})
            for model in MODELS:
                rows = [data[model][key] for key in keys if key in data[model]]
                entry['models'][model] = dict(completed=len(rows), successes=sum(r['success'] for r in rows))
            entry['bn_minus_plain'] = pair(data['expanded_bn'], data['expanded_plain'], keys)
            entry['bn_minus_B0'] = pair(data['expanded_bn'], data['B0'], keys)
            table.append(entry)
        task_tables[part] = table
        comparisons[part] = {}
        for name, subset in groups.items():
            keys = {(task, ep) for task in subset for ep in episodes}
            comparisons[part][name] = dict(expected=len(keys),
                bn_minus_plain=pair(data['expanded_bn'], data['expanded_plain'], keys),
                bn_minus_B0=pair(data['expanded_bn'], data['B0'], keys),
                plain_minus_B0=pair(data['expanded_plain'], data['B0'], keys))
    complete = all(len(rows) == 5000 for rows in data.values())
    terminal = {j['name']: read(W / 'jobs' / j['name'] / 'TERMINAL.json').get('status') for j in manifest['jobs']}
    result = dict(utc=datetime.now(timezone.utc).isoformat(), complete=complete,
        expected_per_model=5000, completed={m: len(v) for m, v in data.items()},
        successes_on_own_completed={m: sum(r['success'] for r in v.values()) for m, v in data.items()},
        comparisons=comparisons, per_task=task_tables, groups=groups, selection=selection,
        progress=progress, terminal_counts=dict(Counter(terminal.values())),
        source_baseline=read(W / 'BASELINE_REUSE.json'),
        interpretation='All50 table retained regardless of direction. first20 task/video choices are exploratory; final80 confirms fixed choices. No missing scene scored as failure. Historical machine/batch remains labeled.')
    atomic(W / 'REPORT.json', result)
    lines = ['# 50 tasks ×100, historical execute50', '',
        f'Complete: {complete}. Old ×20 results are reused by path/SHA; no reruns or double counting.', '',
        '| Model | Completed /5000 | Successes on own completed |', '|---|---:|---:|']
    for model in MODELS:
        lines.append(f'| {model} | {len(data[model])} | {sum(r["success"] for r in data[model].values())} |')
    lines += ['', 'Partial denominators differ. All differences below use paired completed scenes only.', '',
              'First20 selection: ' + (', '.join(selection.get('selected_tasks', [])) if selection else 'WAIT_ALL_50_FIRST20'), '',
              '| Task | B0 | Expanded plain | Expanded bn | Paired bn−plain (pp) |', '|---|---:|---:|---:|---:|']
    for row in task_tables['complete100']:
        values = [f'{row["models"][m]["successes"]}/{row["models"][m]["completed"]}' for m in MODELS]
        difference = row['bn_minus_plain'].get('delta_pp')
        lines.append('| ' + row['task'] + ' | ' + ' | '.join(values) + ' | ' + ('—' if difference is None else f'{difference:+.2f}') + ' |')
    for part in parts:
        lines += ['', part + ' comparisons:', '```json', json.dumps(comparisons[part], indent=2), '```']
    lines += ['', result['interpretation']]
    (W / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    with (W / 'TASKS_ALL50.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'part', 'B0_success', 'B0_n', 'plain_success', 'plain_n', 'bn_success', 'bn_n', 'paired_n', 'bn_plain_pp', 'wins', 'losses'])
        for part, rows in task_tables.items():
            for row in rows:
                nums = [item for model in MODELS for item in (row['models'][model]['successes'], row['models'][model]['completed'])]
                pair_value = row['bn_minus_plain']
                writer.writerow([row['task'], part, *nums, pair_value['n'], pair_value.get('delta_pp'), pair_value.get('wins'), pair_value.get('losses')])
    if selection:
        cases = []
        for task in selection['selected_tasks']:
            keys = [(task, ep) for ep in range(20)]
            for label, wanted in [('illustrative_win', (True, False)), ('illustrative_loss', (False, True))]:
                chosen = next((key for key in keys if (data['expanded_bn'][key]['success'], data['expanded_plain'][key]['success']) == wanted), None)
                if chosen is not None:
                    cases.append(dict(task=task, episode=chosen[1], label=label, models={m: data[m][chosen] for m in MODELS}))
        freeze(W / 'GOOD_CASES.json', dict(source='first20 only; first matching episode in task, not final80',
            chosen_tasks=selection['selected_tasks'], cases=cases, scope='Illustrations only; full successes and failures remain in all50 table'))
    terminal_done = all(status in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for status in terminal.values())
    if complete:
        freeze(W / 'FINAL_RESULT.json', dict(status='COMPLETE', expected_per_model=5000,
            successes={m: sum(r['success'] for r in rows.values()) for m, rows in data.items()},
            source_report=str(W / 'REPORT.json'), automatic_git_push=False))
    if complete or terminal_done:
        if not (W / 'REPORT_READY.json').exists():
            atomic(W / 'REPORT_READY.json', dict(status='COMPLETE' if complete else 'INCOMPLETE_TECHNICAL',
                report=str(W / 'REPORT.json'), utc=result['utc'], automatic_chat_notification=False))
        atomic(W / 'PUBLISH_FILES.json', dict(status='READY_FOR_PUBLICATION',
            files=[dict(path=str(W / name), sha256=sha(W / name))
                   for name in ('REPORT.json', 'REPORT.md', 'TASKS_ALL50.csv', 'REPORT_READY.json')]))
        append_terminal_ledger(result)
    return result


if __name__ == '__main__':
    result = collect()
    print(json.dumps({k: result[k] for k in ('complete', 'completed', 'successes_on_own_completed')}))
