"""Report the sup_s42 whole-task follow-up on the frozen 50×100 r0 panel."""
import datetime as dt
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRIST = HERE.parent
EXPERIMENT = WRIST.parents[1]
HISTORICAL = EXPERIMENT / 'validation/scaleup50_x100_20261112/REPORT.json'
MODELS = ('B0', 'expanded_plain', 'expanded_bn')
G1 = WRIST / 'evaluation'
REUSED = G1 / 'whole/sup_s42'
NEW = HERE / 'whole/sup_s42'


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    temp = path.with_name(f'.{path.name}.{os.getpid()}.pending')
    temp.write_bytes(data)
    temp.replace(path)


def task_score(directory, registration, contract, totals):
    task = directory.name
    summary = directory / 'SUMMARY.json'
    if summary.exists():
        row = load(summary)
        if (row.get('status') != 'COMPLETE' or row.get('task') != task
                or row.get('model') != 'sup_s42' or row.get('episodes') != 100
                or not 0 <= row['successes'] <= 100):
            raise ValueError(f'Unexpected task summary: {summary}')
        return task, (row['successes'], 100, *totals[1:])

    hits = 0
    episodes = set()
    scenes = contract['panels'][task]['scenes']
    for path in (directory / 'episodes' / task).glob('episode*/result.json'):
        row = load(path)
        ep = row['episode']
        if (row.get('complete') is not True or type(row.get('success')) is not bool
                or row.get('model') != 'sup_s42' or row.get('task') != task
                or row.get('replicate') != 0 or row.get('execute_steps') != 50
                or row.get('protocol') != 'clean' or row.get('noise_contract') != registration['noise_contract']
                or row.get('scene_panel_sha256') != registration['panels'][task]['sha256']
                or not 0 <= ep < 100 or path.parent.name != f'episode{ep:03d}' or ep in episodes):
            raise ValueError(f'Unexpected completed episode: {path}')
        if (row['seed'], row['language']) != (scenes[ep]['seed'], scenes[ep]['language']):
            raise ValueError(f'Wrist scene differs from the registered panel: {path}')
        episodes.add(ep)
        hits += row['success']
    baselines = []
    for model, total in zip(MODELS[1:], totals[1:]):
        matched = 0
        if episodes:
            all_outcomes = {}
            for stage in ('first20', 'confirm80'):
                # The historical summarizer checked the checkpoint and r0 noise contract for each row.
                summary = load(HISTORICAL.parent / 'results' / model / task / stage / 'summary.json')
                if (not summary['valid_complete'] or (summary['model'], summary['task'], summary['stage'])
                        != (model, task, stage) or (summary['execute_steps'], summary['denoise_steps']) != (50, 10)):
                    raise ValueError(f'Incompatible historical comparison: {model}/{task}/{stage}')
                for row in summary['rows']:
                    ep = row['episode']
                    if (ep in all_outcomes or not 0 <= ep < 100 or type(row['success']) is not bool
                            or (row['task'], row['seed'], row['language'])
                            != (task, scenes[ep]['seed'], scenes[ep]['language'])):
                        raise ValueError(f'Historical scene mismatch: {model}/{task}/{stage}/{ep}')
                    all_outcomes[ep] = row['success']
            if len(all_outcomes) != 100 or sum(all_outcomes.values()) != total:
                raise ValueError(f'Historical outcomes disagree with the final table: {model}/{task}')
            matched = sum(all_outcomes[ep] for ep in episodes)
        baselines.append(matched)
    return task, (hits, len(episodes), *baselines)


def record_final(progress, total_hits, history):
    batch = 'wrist-full50-20261120-r0'
    final = HERE / 'FULL50.json'
    outcome = dict(evaluation_id=batch, episodes=5000, successes=total_hits,
                   reused_g1_successes=total_hits-progress['new_successes'],
                   new_successes=progress['new_successes'],
                   by_task=progress['successes_by_task'],
                   baseline_successes=dict(zip(MODELS, map(sum, zip(*history.values())))))
    if final.exists() and load(final) != outcome:
        raise ValueError(f'Final results differ from the saved receipt {final}')
    write(final, (json.dumps(outcome, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
    sys.path.insert(0, str(EXPERIMENT / 'eval'))
    import results_ledger_20261030 as ledger
    answer = ledger.append([dict(evaluation_id=batch, name='腕部双路 50×100 全任务补评',
                       status='COMPLETE', seed='s42 / r0', eval_machine='A100-1/2/3',
                       eval_batch=batch, eval_set_n='50 个任务 × 100 场',
                       data_change='原腕部 3000 步权重；复用 G1 四任务，补评其余 46 项',
                       whole=f'{total_hits}/5000',
                       sources=[str(final), str(HERE/'REGISTRATION.json')],
                       verdict='按 clean、execute50、r0 的原场景报告全部 5000 场；保留 G1 未过线记录')])
    write(HERE / 'LEDGER_COMPLETE.json', (json.dumps(answer, indent=2)+'\n').encode())


def refresh():
    result = HERE / 'RESULTS.md'
    previous = HERE / 'PROGRESS.json'
    ledger_receipt = HERE / 'LEDGER_COMPLETE.json'
    final = HERE / 'FULL50.json'
    if (ledger_receipt.exists() and final.exists() and previous.exists() and result.exists()
            and result.stat().st_mtime_ns >= Path(__file__).stat().st_mtime_ns):
        return
    registration = load(HERE / 'REGISTRATION.json')
    reused = set(registration['reused_tasks'])
    remaining = set(registration['remaining_tasks'])
    history = {row['task']: [row['models'][model]['successes'] for model in MODELS]
               for row in load(HISTORICAL)['per_task']['complete100']}
    if (len(reused) != 4 or len(remaining) != 46 or reused & remaining
            or set(history) != reused | remaining):
        raise ValueError('The 4 reused and 46 new tasks must reconstruct the historical panel')

    contract = load(Path(registration['source_contract']))
    def score(t):
        return task_score((REUSED if t in reused else NEW) / t, registration, contract, history[t])
    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = dict(pool.map(score, history))
    reused_hits = sum(scores[t][0] for t in reused)
    reused_count = sum(scores[t][1] for t in reused)
    if (reused_hits, reused_count) != (load(G1 / 'G1.json')['a_successes'], 400):
        raise ValueError('The reused four tasks do not match their G1 receipt')
    hits = sum(scores[t][0] for t in remaining)
    done = sum(scores[t][1] for t in remaining)
    complete_tasks = sum((NEW/t/'SUMMARY.json').is_file() for t in remaining)
    complete = done == 4600 and complete_tasks == 46
    total_hits = reused_hits + hits
    progress = dict(reused=reused_count, new_episodes=done, new_successes=hits,
                    new_complete_tasks=complete_tasks, full_complete=complete,
                    completed_by_task={task: values[1] for task, values in scores.items()},
                    successes_by_task={task: values[0] for task, values in scores.items()},
                    matched_by_task={task: dict(zip(('wrist', 'episodes', 'plain', 'original_bn'), scores[task]))
                                     for task in sorted(remaining) if scores[task][1]})
    sampled = json.dumps(progress, sort_keys=True, ensure_ascii=False, indent=2).encode() + b'\n'
    if (result.exists() and previous.exists() and previous.read_bytes() == sampled
            and result.stat().st_mtime_ns >= Path(__file__).stat().st_mtime_ns and not complete):
        return

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    lines = ['# RoboTwin 腕部双路 50 任务整任务补评', '',
             f'最近一次场数变化或报告更新于北京时间 {now}。本表读取每个任务已落盘的逐场结果。', '',
             '同一腕部模型 sup_s42 第 3000 步，clean、r0，每次执行 50 步。原四任务复用 206/400；首关门槛为 231/400，原判定保留。'
             '本次独立补评其余 46 个任务，每个任务使用历史主表的 100 个场景。', '',
             '| 评测范围 | 已完成场次 | 已完成任务 | 腕部成功数 |',
             '|---|---:|---:|---:|',
             f'| 原四任务（复用） | 400/400 | 4/4 | {reused_hits}/400 |',
             f'| 其余 46 个任务（新评测） | {done}/4600 | {complete_tasks}/46 | {hits}/{done} |' if done
             else '| 其余 46 个任务（新评测） | 0/4600 | 0/46 | — |',
             f'| 全 50 任务 | {done + 400}/5000 | {complete_tasks + 4}/50 | '
             + (f'**{total_hits}/5000（{total_hits / 50:.2f}%）** |' if complete else '满 5000 场后汇总 |'), '',
             '## 新增任务的同场涨跌', '',
             '每行仅统计腕部已出结果的同一组场景，三模型共用任务、场景种子、指令和 r0 噪声规则。'
             '跑满 100 场的任务排在前面，其余按已测场数排列。差值单位为百分点。', '',
             '| 任务 | 已测 /100 | 腕部成功 | 原双路成功 | plain 成功 | 腕部 − 原双路 | 腕部 − plain |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for task in sorted(progress['matched_by_task'], key=lambda t: (-scores[t][1], t)):
        wrist, n, plain, bn = scores[task]
        lines.append(f'| {task} | {n}/100 | {wrist} | {bn} | {plain} | '
                     f'{100*(wrist-bn)/n:+.1f} | {100*(wrist-plain)/n:+.1f} |')
    if done:
        matched_plain = sum(scores[t][2] for t in remaining)
        matched_bn = sum(scores[t][3] for t in remaining)
        lines += ['', f'本轮已返回的 {done} 场合计，腕部 {hits} 次成功，原双路 {matched_bn} 次，plain {matched_plain} 次。'
                  '各任务返回速度不同，50 任务总分按完整任务集汇总。']
    else:
        lines.append('| 等待首个补评场景 | — | — | — | — | — | — |')
    lines += ['',
             '## 全量同协议对照', '',
             '| 模型 | 成功数 / 5000 | 成功率 | 腕部相对该模型 |',
             '|---|---:|---:|---:|']
    for i, label in enumerate(('B0', '扩大 plain', '扩大原双路')):
        count = sum(row[i] for row in history.values())
        delta = f'{(total_hits - count)/50:+.2f}pp' if complete else '待全量完成'
        lines.append(f'| {label} | {count}/5000 | {count/50:.2f}% | {delta} |')
    lines += ['', '## 逐任务成功数', '',
              '| 任务 | 来源 | 腕部成功 / 已测 | B0 /100 | plain /100 | 原双路 /100 | 腕部 − plain | 腕部 − 原双路 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for task, (b0, plain, bn) in history.items():
        success, n = scores[task][:2]
        cell = f'{success}/{n}' if n else '—'
        gap = f'{success-plain:+d}pp | {success-bn:+d}pp' if n == 100 else '— | —'
        lines.append(f'| {task} | {"复用" if task in reused else "补评"} | {cell} | {b0} | {plain} | {bn} | {gap} |')
    lines += ['', '[本轮登记](REGISTRATION.json) · [原四项结果](../evaluation/RESULTS.md) · '
              '[历史 50 任务同场对照](../../../docs/ALL_TASK_RESULTS_20261112.md)', '']
    write(result, '\n'.join(lines).encode())
    write(previous, sampled)
    if complete:
        record_final(progress, total_hits, history)


if __name__ == '__main__':
    refresh()
