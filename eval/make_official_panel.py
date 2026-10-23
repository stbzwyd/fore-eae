"""Write the official evaluation scenes as a build_panels.py-style panel (accepted[i] = official episode i), so that
eval/cf_expert.py can run the RoboTwin expert's counterfactual steps on the E0 scenes (expert feasibility audit only;
these scenes must never enter a training pack). Optionally seeds each output dir with the E0 expert cache so the
expert steps / captions are exactly those of the E0 run.
  SIM python: python make_official_panel.py --tasks @dev_8.txt --panel scene_panels/official_dev8 \
                  --seed-from results/e0_b0_dev8 --out results/s3_cf_official_dev8
"""
import argparse
import json
import shutil
from pathlib import Path

import eae_run

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--tasks', required=True)
parser.add_argument('--panel', type=Path, required=True)
parser.add_argument('--seed-from', type=Path, default=None)
parser.add_argument('--out', type=Path, default=None)
args = parser.parse_args()
tasks = (HERE/args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
contract = json.loads(eae_run.CONTRACT.read_text())
(HERE/args.panel).mkdir(parents=True, exist_ok=False)
copied = 0
for task in tasks:
    scenes = sorted(contract['panels'][task]['scenes'], key=lambda s: s['episode'])
    assert [s['episode'] for s in scenes] == list(range(len(scenes))), task
    (HERE/args.panel/f'{task}.json').write_text(json.dumps(dict(source='official_eval_contract', accepted=[
        dict(seed=s['seed'], language=s['language']) for s in scenes]), indent=1)+'\n')
    if args.seed_from:
        for s in scenes:
            src = HERE/args.seed_from/task/f"episode{s['episode']:03d}"/'expert.pkl'
            if src.exists():
                dst = HERE/args.out/task/f"episode{s['episode']:03d}"
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst/'expert.pkl'); copied += 1
print(dict(tasks=len(tasks), expert_caches_copied=copied))
