"""T7: our eval stack (fixed-50, B0) must reproduce the official episodes exactly."""
import json, sys
from pathlib import Path
import numpy as np
E = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval/results')/sys.argv[1]
R = Path('/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_episodes')
for p in sorted(E.glob('*/episode*/result.json')):
    rel = p.parent.relative_to(E)
    a, b = json.loads(p.read_text()), json.loads((R/rel/'result.json').read_text())
    ca, cb = np.load(p.parent/'trajectory.npz')['commands'], np.load(R/rel/'trajectory.npz')['commands']
    diff = float(np.abs(ca-cb).max()) if ca.shape == cb.shape else None
    print(rel, 'ours', a['success'], a['steps'], len(a['calls']), '| official', b['success'], b['steps'], len(b['calls']),
          '| max|cmd diff|', diff, ca.dtype, cb.dtype)
