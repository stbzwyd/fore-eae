"""G2 report: rescue rate of one mid-episode re-sample (g2_retry.py) per branch point, per task.
  rescued(f)   failed source episodes that succeed after replaying commands[:b] (b = f * step_limit) and continuing
               with a fresh noise replicate (f = 0 is a full restart, not realisable without a reset)
  any(f>0)     rescued by at least one realisable branch (oracle detector + one retry)
  control      replicate-0 branches (the source's own noise; differs from the source only by server numerics)
Projected SR = (source successes + rescued) / episodes: an upper bound for "detect at b, retry once".
  SIM python: python g2_report.py g2_b0_exec25_dev8 > results/g2_b0_exec25_dev8/report.txt
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    name = sys.argv[1]
    root = HERE/'results'/name
    config = json.loads((root/'g2_config.json').read_text())
    episodes = [json.loads(p.read_text()) for p in sorted(root.glob('*/episode*/result.json'))]
    branches = [json.loads(p.read_text()) for p in sorted(root.glob('*/episode*/b*_r*/result.json'))]
    fails = [e for e in episodes if not e['source_success']]
    print(f'{name}: source {config["source"]}')
    print(f'episodes {len(episodes)}  source successes {sum(e["source_success"] for e in episodes)}  '
          f'failed episodes with all branches {len(fails)}  branch runs {len(branches)}')
    replay = [b['replay'] for b in branches if b['b']]
    if replay:
        print(f"replay check: max qpos err {max(r['qpos_err'] for r in replay):.2e}, max state err {max(r['state_err'] for r in replay):.2e}")
    by = collections.defaultdict(dict)  # (task, episode) -> {(b, replicate): branch}
    for b in branches:
        by[b['task'], b['episode']][b['b'], b['replicate']] = b
    tasks = sorted({e['task'] for e in episodes})
    fracs = config['fractions']
    rep = {f: config['replicate_base']+i for i, f in enumerate(fracs)}

    def rescued(keys, f):
        hits = n = 0
        for k in keys:
            for (b, r), x in by[k].items():
                if r == rep[f]:
                    n += 1; hits += x['success']
        return hits, n

    print(f"\n{'task':22s} {'fail':>4s}  " + '  '.join(f'f={f:<4} ' for f in fracs) + '  any(f>0)  any(all)')
    for t in tasks + ['ALL']:
        keys = [k for k in by if t == 'ALL' or k[0] == t]
        if not keys:
            continue
        cells = []
        for f in fracs:
            h, n = rescued(keys, f); cells.append(f'{h:3d}/{n:<3d}')
        real = sum(any(x['success'] for (b, r), x in by[k].items() if r and b) for k in keys)
        full = sum(any(x['success'] for (b, r), x in by[k].items() if r) for k in keys)
        print(f'{t:22s} {len(keys):4d}  ' + '  '.join(cells) + f'  {real:8d}  {full:8d}')
    control = [x for v in by.values() for (b, r), x in v.items() if r == 0]
    if control:
        print(f'\ncontrol (replicate 0, same noise): {sum(x["success"] for x in control)}/{len(control)} succeed')
    n_ep, n_succ = len(episodes), sum(e['source_success'] for e in episodes)
    print(f'\nprojected SR (source {n_succ}/{n_ep}):')
    for f in fracs:
        h, _ = rescued(list(by), f)
        print(f'  retry at f={f}: {n_succ+h}/{n_ep}')
    real = sum(any(x['success'] for (b, r), x in by[k].items() if r and b) for k in by)
    print(f'  any realisable branch (oracle): {n_succ+real}/{n_ep}')
    used = [x['success_at']-x['b'] for v in by.values() for (b, r), x in v.items() if r and x['success']]
    if used:
        print(f'\ncommands from branch to success: median {np.median(used):.0f}, p90 {np.percentile(used, 90):.0f}')


if __name__ == '__main__':
    main()
