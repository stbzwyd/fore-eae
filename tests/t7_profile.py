import sys
from pathlib import Path
import numpy as np
E = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval/results')/sys.argv[1]
R = Path('/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_episodes')
for p in sorted(E.glob('*/episode*/trajectory.npz')):
    rel = p.parent.relative_to(E)
    ca, cb = np.load(p)['commands'], np.load(R/rel/'trajectory.npz')['commands']
    n = min(len(ca), len(cb)); d = np.abs(ca[:n]-cb[:n]).max(-1)
    fa = np.load(p.parent/'physical_trajectory.npz'); fb = np.load(R/rel/'physical_trajectory.npz')
    qa, qb = fa['command_actual_after'], fb['command_actual_after']
    dq = np.abs(qa[:n]-qb[:n]).max(-1)
    print(rel, 'cmd diff at steps 0,1,10,49,50,51,99,100:', [f'{d[i]:.2e}' for i in (0,1,10,49,50,51,99,100) if i < n])
    print('   qpos-after diff steps 0,1,10,49:', [f'{dq[i]:.2e}' for i in (0,1,10,49)])
