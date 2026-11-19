"""Pre-registered held8 G3 using the literal historical r0 rows and calibration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'validation/unseen_e0_20261106'
CONTRACT = HERE / 'EVAL_CONTRACT.json'
FROZEN = HERE / 'HELD8_G3_ROWS.json'
ARMS = ('sup_s42', 'ctrl_s42')
sys.path.insert(0, str(ROOT / 'eval'))


def load(path):
    return Path(path).read_bytes()


def read(path):
    return json.loads(load(path))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference():
    contract = read(CONTRACT)['held8']
    rel = Path(contract['reference'])
    if digest(load(rel)) != contract['reference_sha256']:
        raise ValueError(f'Historical held8 table has changed: {rel}')
    return contract, read(rel), read(rel.with_name('FULL_E0.json'))


def expert_outcomes(task):
    import cf_expert_report
    expert = {}
    for path in sorted((WORK/'feasibility'/task).glob('*/episode*/result.json')):
        episode = read(path)
        for row in episode.get('rows', []):
            if row['kind'] in ('arm','object'):
                expert[(episode['task'],episode['episode'],row['step'],row['caption'])] = cf_expert_report.outcome(row)
    return expert


def value(label, record):
    if label == 'arm':
        return record['arm'] if record['expert'] == 'followed' else None
    if label == 'object_endpoint':
        return record['end'].get('nearer') if record['expert'] == 'followed' else None
    return record['motion_follow'] if record['motion_pair'] == 'grasp->push' else None


def signature(row):
    fields = [row['instruction'], row['frames'], row.get('instruction_frames')]
    return digest(json.dumps(fields, sort_keys=True, separators=(',',':')).encode())


def freeze_rows():
    import e0_v11
    contract, report, full = reference()
    thresholds = full['calibration']
    p90 = {task: entry['p90'] for task,entry in thresholds['tasks'].items()}
    excluded = {tuple(k) for k in full['excluded_keys']}
    labels = {'arm':'arm', 'object':'object_endpoint', 'motion':'grasp_push'}

    def historical_task(task):
        desc = read(contract['descriptors'][task]['expanded_plain'])
        rows, _ = e0_v11.load(desc['out'], expert_outcomes(task), p90)
        selected = []
        for key, record in sorted(rows.items()):
            if key in excluded or key[3] not in labels:
                continue
            label = labels[key[3]]
            metric = value(label, record)
            if metric is not None:
                selected.append(dict(key=list(key), label=label, plain=bool(metric), signature=signature(record['row'])))
        return len(rows), selected

    with ThreadPoolExecutor(8) as pool:
        batches = list(pool.map(historical_task, report['tasks']))
    if sum(total for total,_ in batches) != full['paired']:
        raise ValueError('Historical expanded_plain keys differ from the common five-model table')
    cells = [item for _,batch in batches for item in batch]
    for label in contract['panels']:
        target = report['panels'][label]
        items = [r for r in cells if r['label'] == label]
        if len(items) != target['n'] or sum(r['plain'] for r in items) != target['successes']['expanded_plain']:
            raise ValueError(f'Cannot reproduce {label} on the registered historical rows')
    return dict(reference_sha256=contract['reference_sha256'], calibration_sha256=thresholds['calibration_sha256'],
                full_reference_sha256=digest(load(Path(contract['reference']).with_name('FULL_E0.json'))),
                historical_paired=full['paired'], historical_trivial_excluded=len(excluded), rows=cells)


def score(out_root):
    out = Path(out_root).resolve()
    contract, report, full = reference()
    paths = {(arm,task): out/f'held8_{arm}_{task}_r0' for arm in ARMS for task in report['tasks']}
    return _score_paths(contract, report, full, paths)


def _score_paths(contract, report, full, paths):
    import e0_v11
    pending = []
    for (arm,task),path in paths.items():
        summary = read(path/'summary.json') if (path/'summary.json').is_file() else {}
        if not (summary.get('complete') and summary['episodes']==summary['expected']==20):
            pending.append(dict(arm=arm,task=task,completed=summary.get('episodes'),expected=20))
    if pending:
        return dict(status='WAIT',pending=pending, gate='G3')
    frozen = read(FROZEN)
    if (frozen['reference_sha256'] != contract['reference_sha256']
            or frozen['full_reference_sha256'] != digest(load(Path(contract['reference']).with_name('FULL_E0.json')))
            or frozen['calibration_sha256'] != full['calibration']['calibration_sha256']):
        raise ValueError('Frozen G3 eligibility no longer matches the held8 reference')
    p90 = {task: item['p90'] for task,item in full['calibration']['tasks'].items()}
    maps = {arm:{} for arm in ARMS}
    diagnostics = {arm:{} for arm in ARMS}

    def read_task(task):
        expert = expert_outcomes(task)
        return task, {arm: e0_v11.load(str(paths[arm,task]),expert,p90) for arm in ARMS}
    with ThreadPoolExecutor(8) as pool:
        for task, outputs in pool.map(read_task,report['tasks']):
            for arm,(rows,diag) in outputs.items():
                maps[arm].update(rows)
                diagnostics[arm][task] = diag
    empty = {arm:{tuple(key) for diag in diagnostics[arm].values() for key in diag['empty_traces']} for arm in ARMS}
    models = ('expanded_plain', *ARMS)
    paired = {model:{} for model in models}
    issues = []
    eligible = {label:[] for label in contract['panels']}
    for spec in frozen['rows']:
        key, label = tuple(spec['key']), spec['label']
        eligible[label].append(key)
        paired['expanded_plain'][key] = spec['plain']
        for arm in ARMS:
            rec = maps[arm].get(key)
            if rec is None:
                reason = 'missing'
            elif rec['trivial']:
                reason = 'trivial'
            elif signature(rec['row']) != spec['signature']:
                reason = 'different_caption_or_frames'
            elif value(label,rec) is None:
                reason = 'unscorable'
            elif key in empty[arm] or not rec['row'].get('actions',0):
                reason = 'empty_trajectory'
            else:
                paired[arm][key] = value(label,rec)
                continue
            issues.append(dict(key=list(key),label=label,arm=arm,reason=reason))
    result = dict(gate='G3', audit_issues=issues, diagnostics=diagnostics,
                  frozen_rows_sha256=digest(load(FROZEN)), calibration_sha256=frozen['calibration_sha256'],
                  historical_reference=contract['reference'], panels={})
    for label,keys in eligible.items():
        common = [key for key in keys if all(key in paired[model] for model in models)]
        target = report['panels'][label]
        if (len(keys)!=target['n'] or sum(paired['expanded_plain'][k] for k in keys)!=target['successes']['expanded_plain']):
            raise ValueError(f'Frozen plain counts changed for {label}')
        counts = {model:sum(paired[model][k] for k in common) for model in models}
        stats = e0_v11.paired_stats(common, [paired[m] for m in models], lambda outcome: outcome)
        result['panels'][label] = dict(frozen_n=len(keys),comparable_n=len(common),successes_on_common=counts,
                                      registered_plain_successes=target['successes']['expanded_plain'],
                                      paired_stats=stats, model_order=models)
    if issues:
        result['status']='INCOMPARABLE'
        return result
    macro = {m:sum(sum(paired[m][k] for k in keys)/len(keys) for keys in eligible.values())/len(eligible)
             for m in models}
    delta = 100*(macro['sup_s42']-macro['expanded_plain'])
    limit = read(CONTRACT)['gates']['G3']['minimum_relative_to_plain_pp']
    result.update(macro=macro,delta_sup_minus_plain_pp=delta,minimum_delta_pp=limit,
                  status='PASS' if delta+1.e-10>=limit else 'FAIL')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    cli = parser.add_mutually_exclusive_group(required=True)
    cli.add_argument('--freeze',action='store_true')
    cli.add_argument('--out',type=Path,help='Root of the held8_<arm>_<task>_r0 result directories')
    args=parser.parse_args()
    if args.freeze:
        data=freeze_rows()
        if FROZEN.exists():
            if data != read(FROZEN):
                raise ValueError('Historical G3 rows changed')
        else:
            with FROZEN.open('x') as stream:
                json.dump(data,stream,indent=2)
                stream.write('\n')
        print(json.dumps({label:sum(r['label']==label for r in data['rows']) for label in ('arm','object_endpoint','grasp_push')}))
    else:
        print(json.dumps(score(args.out), allow_nan=False, indent=2))
