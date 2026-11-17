from pathlib import Path
import json,os,datetime
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/interface_diagnosis_20261117';OLD=E/'validation/sibling_swap_probe_20261116'
TASKS=['blocks_ranking_rgb','stack_blocks_three','pick_diverse_bottles','pick_dual_bottles']
def read(p):return json.loads(Path(p).read_text())
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2));t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
