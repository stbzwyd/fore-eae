"""Paired per-task E1 success of several eae_launch arms (dev8 tasks, episodes present in all arms).
  python e1_compare.py e1_b0_exec25_dev1+e1_b0_exec25_dev2 e1_s3v1_exec25_dev8 ...   ('+' merges result dirs)
  noise replicates: ',' separates replicates of one arm, paired by position (replicate i of every arm):
  python e1_compare.py e1_b0_exec25_dev1+e1_b0_exec25_dev2,e1r1_b0_exec25_dev8 e1_s3v2_exec25_dev8,e1r1_s3v2_exec25_dev8
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'results'


def load(spec):
    out = {}
    for rep, group in enumerate(spec.split(',')):
        for name in group.split('+'):
            for p in (HERE / name).glob('*/episode*/result.json'):
                r = json.loads(p.read_text())
                if 'success' in r:
                    out[r['task'], rep, r['episode']] = bool(r['success'])
    return out


arms = [load(s) for s in sys.argv[1:]]
keys = sorted(set.intersection(*(set(a) for a in arms)))
tasks = sorted({k[0] for k in keys})
print(f"paired episodes {len(keys)}")
print(f"{'task':22s}" + ''.join(f'{s.split("+")[0].split(",")[0][:20]:>22s}' for s in sys.argv[1:]))
for t in tasks + ['ALL']:
    ks = [k for k in keys if t == 'ALL' or k[0] == t]
    print(f'{t:22s}' + ''.join(f'{sum(a[k] for k in ks):>16d}/{len(ks):<5d}' for a in arms))
for s, a in zip(sys.argv[2:], arms[1:]):
    w = sum(a[k] and not arms[0][k] for k in keys); l = sum(arms[0][k] and not a[k] for k in keys)
    print(f'{s}: win/loss vs {sys.argv[1]}: {w}/{l}')
