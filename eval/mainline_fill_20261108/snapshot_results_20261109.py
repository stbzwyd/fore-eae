"""Read-only current-result snapshot, preserving all existing reports."""
from pathlib import Path
import importlib.util,json,shutil
E=Path(__file__).resolve().parents[2];W=E/'validation/results_20261109_1000'
spec=importlib.util.spec_from_file_location('morning_held_snapshot',E/'eval/unseen_e0_20261106/report.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def save(p,v):
 if p.name=='SIX_PANEL.json':(W/f"HELD8_R{v['replicate']}.json").write_text(json.dumps(v,indent=2)+'\n')
 elif p.name=='FULL_E0.json':(W/(p.parent.name+'_FULL.json')).write_text(json.dumps(v,indent=2)+'\n')
m.put=save;m.report_once()
for rep in [0,1]:
 p=W/f'HELD8_R{rep}.json'
 if not p.exists():
  latest=json.loads((m.W/f'LATEST_R{rep}.json').read_text());shutil.copy2(latest['report'],p)
 d=json.loads(p.read_text());print(json.dumps(dict(rep=rep,tasks=len(d['tasks']),panels={k:dict(n=v['n'],successes=v['successes'])for k,v in d['panels'].items()})))
