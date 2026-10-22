"""Paired follow of two step_eval arms split by episode range (seen vs unseen training scenes).
  SIM python: python s3_e0_split.py e0_b0_dev8 e0_s3v1_dev8 0-9 10-19
"""
import sys
import numpy as np
from s3_e0_compare import load, FEASIBLE

a, b = load(sys.argv[1]), load(sys.argv[2])
for rng in sys.argv[3:]:
    lo, hi = map(int, rng.split('-'))
    keys = [k for k in set(a) & set(b) if lo <= k[1] <= hi]
    print(f'episodes {rng}: paired {len(keys)}, scenes {len({k[:2] for k in keys})}')
    for cond, metric in (('step', 'success'), ('task', 'success'), ('arm', 'arm'), ('object', 'object')):
        for sub in ('all', 'feasible'):
            ks = [k for k in keys if k[3] == cond and (sub == 'all' or a[k]['verb'] in FEASIBLE.get(cond, ()))
                  and a[k][metric] is not None and b[k][metric] is not None]
            if ks:
                x, y = np.array([a[k][metric] for k in ks], float), np.array([b[k][metric] for k in ks], float)
                print(f'  {cond}/{sub:9s} n={len(ks):4d}  {x.mean():.3f} -> {y.mean():.3f}  win/loss {(y > x).sum()}/{(y < x).sum()}')
