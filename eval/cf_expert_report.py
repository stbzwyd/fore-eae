"""Report of a cf_expert.py run: per task and variant kind, how many counterfactual step captions the expert can
execute (followed = usable demonstration), cannot (plan_failed / precondition = can_follow=false labels) or that
the pipeline does not cover (unsupported / unchecked / error); the 'true' rows check the pipeline itself.
Single-frame hover steps are re-judged with cf_expert.hovered from the stored start/end states (runs started
before 2026-10-22 09:00Z used an other-arm margin, which fails when the idle arm's home is near the object).

  python cf_expert_report.py results/s3_cf_dev8_ep0_9   (writes report.json + report.txt there)
"""
import collections
import json
from pathlib import Path
import sys

import cf_expert

OUTCOMES = ('followed', 'not_followed', 'unchecked', 'plan_failed', 'precondition', 'unsupported', 'error')


def outcome(r):
    if r['label'] != 'execute': return r['label']
    if r.get('plan_success') and len(r['frames']) == 1 and r['frames'][0]['verb'] == 'hover':
        f = r['frames'][0]
        ok, _ = cf_expert.hovered(r['end'][f"{f['arm']}_ee"], r['start'][f"{f['arm']}_ee"], f['obj'], r['start_objects'])
        return 'followed' if ok else 'not_followed'
    return r.get('result', 'error')


def main():
    run = Path(sys.argv[1])
    results = [json.loads(p.read_text()) for p in sorted(run.glob('*/episode*/result.json'))]
    rows = [dict(r, task=res['task'], episode=res['episode']) for res in results for r in res.get('rows', [])]
    skipped = [f"{res['task']}/{res['episode']}" for res in results if res.get('skipped')]
    table = collections.defaultdict(collections.Counter)
    verbs = collections.defaultdict(collections.Counter)
    frames, seconds = collections.Counter(), []
    for r in rows:
        o = outcome(r)
        table[r['task'], r['kind']][o] += 1
        table['ALL', r['kind']][o] += 1
        if r['kind'] != 'true':
            f = next((g for g, d in zip(r['frames'], r['demo_frames']) if g != d), r['frames'][0])
            verbs[f"{r['kind']}:{f['verb']}"][o] += 1
        if o == 'followed' and r['kind'] != 'true': frames[r['task']] += r.get('frames_recorded', 0)
        if r['label'] == 'execute' and 'elapsed_s' in r: seconds.append(r['elapsed_s'])
    lines = [f'{run.name}: {len(results)} scenes ({len(skipped)} skipped: expert failed), {len(rows)} rows, '
             f'{len(seconds)} executed, mean {sum(seconds)/max(len(seconds), 1):.0f} s per executed variant', '',
             f"{'task/kind':32s} {'n':>4s} " + ' '.join(f'{o[:10]:>10s}' for o in OUTCOMES) + '  follow|executed&checked']
    for (task, kind), c in sorted(table.items(), key=lambda kv: (kv[0][0] == 'ALL', kv[0])):
        checked = c['followed'] + c['not_followed'] + c['plan_failed']
        rate = f'  {c["followed"]/checked:.2f} ({checked})' if checked else ''
        lines.append(f'{task[:24]+"/"+kind:32s} {sum(c.values()):4d} ' + ' '.join(f'{c[o]:10d}' for o in OUTCOMES) + rate)
    lines += ['', 'counterfactual kind:verb (the rewritten frame)']
    for key, c in sorted(verbs.items()):
        lines.append(f'{key:32s} {sum(c.values()):4d} ' + ' '.join(f'{c[o]:10d}' for o in OUTCOMES))
    lines += ['', 'frames of followed counterfactual demos per task: ' + json.dumps(dict(frames))]
    report = dict(run=str(run), scenes=len(results), skipped=skipped, rows=len(rows),
                  table={f'{t}/{k}': dict(c) for (t, k), c in table.items()}, verbs={k: dict(c) for k, c in verbs.items()},
                  followed_frames=dict(frames), mean_executed_s=sum(seconds)/max(len(seconds), 1))
    (run/'report.json').write_text(json.dumps(report, indent=1)+'\n')
    (run/'report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
