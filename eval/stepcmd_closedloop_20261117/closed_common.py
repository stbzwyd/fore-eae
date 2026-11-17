from pathlib import Path
import json,os,hashlib,datetime
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/stepcmd_closedloop_20261117'
TASKS=['blocks_ranking_rgb','stack_blocks_three','pick_diverse_bottles','pick_dual_bottles','click_bell']
MODELS=['expanded_plain','expanded_bn','B0']
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=lambda x:x.tolist()));q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def panel():return read(W/'PANEL.json')
