"""Score the fixed LIBERO-Plus panel and keep local per-variant comparisons."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

OUT = Path(__file__).resolve().parent / 'eval_plus'
MODELS = {'bottleneck': '双路', 'official': '官方 π0.5'}
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def summarize(out):
    panel = json.loads((out / 'scenes.json').read_text())
    scenes = {(r['suite'], r['task_index']): r for r in panel}
    if len(scenes) != 10030 or len(panel) != len(scenes):
        raise ValueError('Expected 10,030 unique LIBERO-Plus variants')
    results = {}
    scores = defaultdict(Counter)
    for model in MODELS:
        indexed = {}
        for path in (out / model).glob('libero_*/*.json'):
            row = json.loads(path.read_text())
            key = (row['suite'], row['task_index'])
            expected = scenes[key]
            if (path != out / model / key[0] / f'{key[1]}.json' or
                    row['model'] != model or row['task'] != expected['task'] or
                    row['category'] != expected['category'] or
                    row['initial_state_sha256'] != expected['initial_state_sha256'][0] or
                    type(row['success']) is not bool or key in indexed):
                raise ValueError(f'Result does not match the frozen variant: {path}')
            indexed[key] = row
            for group in (key[0], expected['category'], '全部'):
                scores[model, group].update(episodes=1, successes=int(row['success']))
        results[model] = indexed
    return scenes, results, scores


def write(out=OUT):
    scenes, results, scores = summarize(out)
    totals = Counter(r['category'] for r in scenes.values())
    totals.update(r['suite'] for r in scenes.values())
    totals['全部'] = len(scenes)
    groups = ['全部', *SUITES, *sorted(set(r['category'] for r in scenes.values()))]
    lines = ['# LIBERO-Plus 零样本成功率', '',
             '每个变体使用一个冻结初态。各格列出成功数和已测数，跑完整个分组后给出成功率。', '',
             '| 分组 | 计划场次 | 双路 | 官方 π0.5 |', '|---|---:|---:|---:|']
    for group in groups:
        cells = []
        for model in MODELS:
            counts = scores[model, group]
            hits, n = counts['successes'], counts['episodes']
            cell = f'{hits}/{n}' if n else '待测'
            if n == totals[group]:
                cell += f'（{100 * hits/n:.2f}%）'
            cells.append(cell)
        lines.append('| ' + ' | '.join([group, str(totals[group]), *cells]) + ' |')
    common = results['bottleneck'].keys() & results['official'].keys()
    if len(common) == len(scenes):
        outcomes = Counter()
        with NamedTemporaryFile('w', newline='', dir=out, delete=False) as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(['suite', 'task_index', 'task', 'category', 'initial_state_sha256',
                                 'bottleneck_success', 'official_success'])
            for key in scenes:
                left, right = (results[m][key] for m in MODELS)
                for field in ('reset_seed', 'noise_seed', 'renderer'):
                    if left[field] != right[field]:
                        raise ValueError(f'Unpaired {field}: {key}')
                ids = (left['success'], right['success'])
                outcomes[ids] += 1
                csv_writer.writerow([*key, left['task'], left['category'], left['initial_state_sha256'],
                                     int(ids[0]), int(ids[1])])
        Path(f.name).replace(out / 'PAIRED_EPISODES.csv')
        lines.extend(['', f"同一变体中，双方成功 {outcomes[True, True]} 场，双路独赢 {outcomes[True, False]} 场，"
                      f"官方独赢 {outcomes[False, True]} 场，双方失败 {outcomes[False, False]} 场。"])
    with NamedTemporaryFile('w', encoding='utf-8', dir=out, delete=False) as f:
        f.write('\n'.join(lines) + '\n')
    Path(f.name).replace(out / 'RESULTS.md')
    if out == OUT:
        register_completed(out, scores, groups)


def register_completed(out, scores, groups):
    from datetime import datetime, timezone

    ledger_dir = OUT.parent.parent / '20261020_eae/eval'
    sys.path.insert(0, str(ledger_dir))
    import results_ledger_20261030 as ledger
    panel = json.loads((out / 'PANEL_READY.json').read_text())
    for model, label in MODELS.items():
        counts = scores[model, '全部']
        if counts['episodes'] != panel['count']:
            continue
        receipt = out / f'{model}_FINAL.json'
        summary = dict(model=model, panel_sha256=panel['scenes_sha256'],
                       by_group={g: dict(scores[model, g]) for g in groups})
        if receipt.exists():
            if json.loads(receipt.read_text()) != summary:
                raise ValueError(f'Final Plus results changed for {model}')
        else:
            with NamedTemporaryFile('w', encoding='utf-8', dir=out, delete=False) as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            Path(f.name).replace(receipt)
        ledger.append([dict(evaluation_id=f'libero-plus-20261119-{model}', name=f'LIBERO-Plus {label}',
                            status='COMPLETE', seed='初态 0，同变体共享噪声',
                            eval_machine='A100-3', eval_batch='20261119-plus-10030',
                            eval_set_n='10030 个变体，每个一场', data_change='标准 LIBERO 权重零样本评测',
                            whole=f"{counts['successes']}/{counts['episodes']}",
                            sources=[str(receipt), str(out / 'PANEL_READY.json')],
                            verdict='按冻结变体总数计成功率，七项扰动分开报告',
                            observed_utc=datetime.now(timezone.utc).isoformat())])


if __name__ == '__main__':
    write()
