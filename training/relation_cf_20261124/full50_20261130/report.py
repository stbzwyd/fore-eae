"""Live & final report for CORD + Rel-CF (relation_s42) on the frozen 50x100 r0 panel."""
import datetime as dt
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL_DIR = HERE.parent
EXPERIMENT = REL_DIR.parents[1]
NOCF_REPORT = EXPERIMENT / 'validation/converge2x2_20261120/NOCF_FULL50_REPORT.json'
SCALE_HIST = EXPERIMENT / 'validation/scaleup50_x100_20261112/REPORT.json'
REUSED = REL_DIR / 'evaluation/whole/relation_s42'
NEW = HERE / 'whole/relation_s42'

CAT_CONTACT = {
    'click_bell', 'click_alarmclock', 'press_stapler', 'turn_switch',
    'beat_block_hammer', 'stamp_seal', 'open_laptop', 'open_microwave',
    'grab_roller', 'move_playingcard_away',
}
CAT_BIMANUAL = {
    'handover_block', 'handover_mic', 'lift_pot', 'dump_bin_bigbin',
    'shake_bottle', 'shake_bottle_horizontally', 'rotate_qrcode', 'scan_object',
    'hanging_mug', 'put_object_cabinet',
}
CAT_MULTI = {
    'stack_blocks_two', 'stack_blocks_three', 'stack_bowls_two', 'stack_bowls_three',
    'blocks_ranking_rgb', 'blocks_ranking_size', 'pick_dual_bottles', 'pick_diverse_bottles',
    'place_dual_shoes', 'place_burger_fries', 'put_bottles_dustbin', 'place_cans_plasticbox',
}


def load(path):
    return json.loads(Path(path).read_bytes())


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
                or row.get('model') != 'relation_s42' or row.get('episodes') != 100
                or not 0 <= row['successes'] <= 100):
            raise ValueError(f'Unexpected task summary: {summary}')
        return task, (row['successes'], 100, totals['expanded_plain'], totals['expanded_bn'])

    hits = 0
    episodes = set()
    scenes = contract['panels'][task]['scenes']
    for path in (directory / 'episodes' / task).glob('episode*/result.json'):
        row = load(path)
        ep = row['episode']
        if (row.get('complete') is not True or type(row.get('success')) is not bool
                or row.get('model') != 'relation_s42' or row.get('task') != task
                or row.get('replicate') != 0 or row.get('execute_steps') != 50
                or row.get('protocol') != 'clean' or row.get('noise_contract') != registration['noise_contract']
                or row.get('scene_panel_sha256') != registration['panels'][task]['sha256']
                or not 0 <= ep < 100 or path.parent.name != f'episode{ep:03d}' or ep in episodes):
            raise ValueError(f'Unexpected completed episode: {path}')
        if (row['seed'], row['language']) != (scenes[ep]['seed'], scenes[ep]['language']):
            raise ValueError(f'Scene differs from registered panel: {path}')
        episodes.add(ep)
        hits += row['success']

    baselines = []
    for model in ('expanded_plain', 'expanded_bn'):
        matched = 0
        if episodes:
            all_outcomes = {}
            for stage in ('first20', 'confirm80'):
                s = load(SCALE_HIST.parent / 'results' / model / task / stage / 'summary.json')
                for r in s['rows']:
                    all_outcomes[r['episode']] = r['success']
            matched = sum(all_outcomes[ep] for ep in episodes)
        baselines.append(matched)
    return task, (hits, len(episodes), *baselines)


def record_final(progress, total_hits, history):
    batch = 'relation-full50-20261130-r0'
    final = HERE / 'FULL50.json'
    outcome = dict(
        evaluation_id=batch,
        episodes=5000,
        successes=total_hits,
        reused_4task_successes=total_hits - progress['new_successes'],
        new_successes=progress['new_successes'],
        by_task=progress['successes_by_task'],
        baseline_successes={
            m: sum(v[m] for v in history.values())
            for m in ('B0', 'nocf_plain', 'nocf_bn', 'expanded_plain', 'expanded_bn')
        },
    )
    if final.exists() and load(final) != outcome:
        raise ValueError(f'Final results differ from saved receipt {final}')
    write(final, (json.dumps(outcome, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode())
    sys.path.insert(0, str(EXPERIMENT / 'eval'))
    import results_ledger_20261030 as ledger
    answer = ledger.append([dict(
        evaluation_id=batch,
        name='CORD + Rel-CF (relation_s42) 50×100 全任务补评',
        status='COMPLETE',
        seed='s42 / r0',
        eval_machine='A100-1/2/3',
        eval_batch=batch,
        eval_set_n='50 个任务 × 100 场',
        data_change='relation_cf_20261124_s42/3000 权重；复用已测 4 任务 (209/400)，补评其余 46 任务',
        whole=f'{total_hits}/5000 ({total_hits/50:.2f}%)',
        sources=[str(final), str(HERE / 'REGISTRATION.json')],
        verdict='按 clean、execute50、r0 冻结场景完整报告全部 5000 场',
    )])
    write(HERE / 'LEDGER_COMPLETE.json', (json.dumps(answer, indent=2) + '\n').encode())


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
    history = {
        row['task']: {m: row['models'][m]['successes'] for m in ('B0', 'nocf_plain', 'nocf_bn', 'expanded_plain', 'expanded_bn')}
        for row in load(NOCF_REPORT)['per_task']['complete100']
    }
    contract = load(Path(registration['source_contract']))

    def score(t):
        return task_score((REUSED if t in reused else NEW) / t, registration, contract, history[t])

    with ThreadPoolExecutor(max_workers=8) as pool:
        scores = dict(pool.map(score, history))

    reused_hits = sum(scores[t][0] for t in reused)
    reused_count = sum(scores[t][1] for t in reused)
    if (reused_hits, reused_count) != (209, 400):
        raise ValueError(f'Reused 4 tasks mismatch: got {(reused_hits, reused_count)}, expected (209, 400)')

    hits = sum(scores[t][0] for t in remaining)
    done = sum(scores[t][1] for t in remaining)
    complete_tasks = sum((NEW / t / 'SUMMARY.json').is_file() for t in remaining)
    complete = done == 4600 and complete_tasks == 46
    total_hits = reused_hits + hits

    progress = dict(
        reused=reused_count,
        reused_successes=reused_hits,
        new_episodes=done,
        new_successes=hits,
        new_complete_tasks=complete_tasks,
        full_complete=complete,
        completed_by_task={task: values[1] for task, values in scores.items()},
        successes_by_task={task: values[0] for task, values in scores.items()},
        matched_by_task={
            task: dict(zip(('relation_s42', 'episodes', 'plain', 'cord_base'), scores[task]))
            for task in sorted(remaining) if scores[task][1]
        },
    )
    sampled = json.dumps(progress, sort_keys=True, ensure_ascii=False, indent=2).encode() + b'\n'
    if (result.exists() and previous.exists() and previous.read_bytes() == sampled
            and result.stat().st_mtime_ns >= Path(__file__).stat().st_mtime_ns and not complete):
        return

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    lines = [
        '# RoboTwin `CORD + Rel-CF` (`relation_s42`) 50×100 全任务补评',
        '',
        f'最近更新时间（北京）：`{now}`。协议：`clean`, `execute=50`, `denoise=10`, `r0` 冻结契约。',
        '',
        '| 评测范围 | 已完成场次 | 已完成任务 | `CORD + Rel-CF` 成功数 |',
        '|---|---:|---:|---:|',
        f'| 原四任务（复用） | 400/400 | 4/4 | {reused_hits}/400 (52.25%) |',
        f'| 其余 46 任务（补评） | {done}/4600 | {complete_tasks}/46 | {hits}/{done} |' if done
        else '| 其余 46 任务（补评） | 0/4600 | 0/46 | — |',
        f'| **全 50 任务合计** | **{done + 400}/5000** | **{complete_tasks + 4}/50** | '
        + (f'**{total_hits}/5000（{total_hits / 50:.2f}%）** |' if complete else f'当前已测 {total_hits}/{done + 400}（满 5000 场后定稿） |'),
        '',
    ]

    if complete:
        all_t = set(history)
        cat_place = all_t - CAT_CONTACT - CAT_BIMANUAL - CAT_MULTI
        c_con = sum(scores[t][0] for t in CAT_CONTACT) / len(CAT_CONTACT)
        c_bim = sum(scores[t][0] for t in CAT_BIMANUAL) / len(CAT_BIMANUAL)
        c_plc = sum(scores[t][0] for t in cat_place) / len(cat_place)
        c_mul = sum(scores[t][0] for t in CAT_MULTI) / len(CAT_MULTI)
        lines += [
            '## 四大物理操作类别汇总（可直接对照论文表 2）',
            '',
            '| 模型 | 全 50 任务 | 接触与铰接 (10) | 双臂协同与工具 (10) | 常规桌面拾放 (18) | 多物体堆叠排序 (12) |',
            '|---|---:|---:|---:|---:|---:|',
            f'| **CORD + Rel-CF (`relation_s42`)** | **{total_hits/50:.1f}%** ({total_hits}) | **{c_con:.1f}%** | **{c_bim:.1f}%** | **{c_plc:.1f}%** | **{c_mul:.1f}%** |',
            '',
        ]

    lines += [
        '## 新增 46 任务的同场配对进度',
        '',
        '| 任务 | 已测 /100 | `CORD + Rel-CF` | 原 `CORD` | `π0.5 + CF` | 相对原 `CORD` | 相对 `π0.5 + CF` |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    if done:
        for task in sorted(progress['matched_by_task'], key=lambda t: (-scores[t][1], t)):
            rel, n, plain, bn = scores[task]
            lines.append(f'| {task} | {n}/100 | {rel} | {bn} | {plain} | {100*(rel-bn)/n:+.1f}pp | {100*(rel-plain)/n:+.1f}pp |')
        matched_plain = sum(scores[t][2] for t in remaining)
        matched_bn = sum(scores[t][3] for t in remaining)
        lines += [
            '',
            f'新增已测 `{done}` 场同场景合计：`CORD + Rel-CF` **{hits}** 次，原 `CORD` **{matched_bn}** 次（差值 `{hits - matched_bn:+d}` 场），`π0.5 + CF` **{matched_plain}** 次（差值 `{hits - matched_plain:+d}` 场）。',
        ]
    else:
        lines.append('| 等待首个补评场景完成 | — | — | — | — | — | — |')

    write(result, ('\n'.join(lines) + '\n').encode())
    write(previous, sampled)
    if complete:
        record_final(progress, total_hits, history)


if __name__ == '__main__':
    refresh()
