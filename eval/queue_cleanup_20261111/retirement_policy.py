"""Persistent retirement applies only to old queue entry points, never live workers."""
import json
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def retired(key):
 p=Path(__file__).with_name('RETIREMENTS.json')
 return key in (json.loads(p.read_text()).get('retired_queue_keys',[]) if p.exists() else [])
def guard(key):
 if retired(key):
  print(json.dumps(dict(status='RETIRED_BY_USER',queue=key,new_gpu_started=False)))
  raise SystemExit(0)
