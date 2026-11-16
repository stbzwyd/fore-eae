"""Append complete paired rep1 task results; never replace historical tables."""
import datetime
import fcntl
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2]
DOC = E/'docs/ALL_TASK_RESULTS_20261112.md'
BATCH = E/'validation/bigdiff_rep1_20261116'

def append_completed():
    manifest = json.loads((BATCH/'MANIFEST.json').read_text())
    candidates = []
    for task in manifest['tasks']:
        records = {}
        sources = {}
        for model in ('expanded_plain', 'expanded_bn'):
            job = next(j for j in manifest['jobs']+manifest['reused']
                       if j['task'] == task and j['model'] == model)
            source = Path(job['summary'])
            sources[model] = str(source)
            if not source.exists():
                break
            rows = json.loads(source.read_text()).get('rows', [])
            by_episode = {r['episode']: r for r in rows}
            if len(rows) != 100 or set(by_episode) != set(range(100)):
                break
            records[model] = by_episode
        if len(records) != 2:
            continue
        p, b = records['expanded_plain'], records['expanded_bn']
        assert all(p[i]['seed'] == b[i]['seed'] for i in range(100)), task
        ps = sum(bool(p[i]['success']) for i in range(100))
        bs = sum(bool(b[i]['success']) for i in range(100))
        wins = sum(bool(b[i]['success']) and not p[i]['success'] for i in range(100))
        losses = sum(bool(p[i]['success']) and not b[i]['success'] for i in range(100))
        candidates.append((task, ps, bs, wins, losses, sources))
    added = []
    with (BATCH/'all_task_backfill.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = DOC.read_text()
        chunks = []
        header = '<!-- rep1-complete-backfill-20261116 -->'
        if header not in existing:
            chunks.append('\n\n'+header+'\n## 2026-11-16 新噪声复测：完成后自动回填\n\n'
                '每5分钟检查一次，仅两模型同任务均完成100场时追加；原轮结果保留。'
                '扩大普通与扩大双路均为s42，execute50，评测噪声rep1，A100-1/2；'
                '其中5项双路复用已完成rep1（来源机器以原记录为准）。'
                'B0本轮未复测，不将历史B0冒充rep1。'
                '进行中进度见 [运行看板](../task_runing.md)，跨轮最低/最高另见'
                ' [案例表](SELECTED_WORST_BEST_CASES_20261116.md)。\n')
        for task, ps, bs, wins, losses, sources in candidates:
            marker = f'<!-- rep1-complete-20261116:{task} -->'
            if marker in existing:
                continue
            chunks.append(f'\n{marker}\n### {task} · rep1 完整100场\n\n'
                '|任务|普通成功/100|双路成功/100|双路−普通 pp|双路赢/输|\n'
                '|---|---:|---:|---:|---:|\n'
                f'|{task}|{ps}|{bs}|{bs-ps:+d}|{wins}/{losses}|\n\n'
                f'来源：普通 `{sources["expanded_plain"]}`；双路 `{sources["expanded_bn"]}`。\n')
            added.append(task)
        if chunks:
            with DOC.open('a') as out:
                out.write(''.join(chunks))
        receipt = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       complete_pairs=len(candidates),total_tasks=len(manifest['tasks']),
                       newly_appended=added,destination=str(DOC))
        (BATCH/'ALL_TASK_BACKFILL.json').write_text(json.dumps(receipt,indent=2))
    return receipt

if __name__ == '__main__':
    print(json.dumps(append_completed()))
