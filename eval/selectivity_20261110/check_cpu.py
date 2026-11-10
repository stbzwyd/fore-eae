"""Small CPU checks for immutable sampling and frame-weighted summaries."""
from pathlib import Path
import datetime,importlib.util,json,hashlib
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('selectivity_probe',H/'probe.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
panel=p.read(H/'PANEL.json');samples=panel['samples']
checks={
 '320_unique_frames':len(samples)==320 and len({s['id'] for s in samples})==320,
 'proxy_strata_disjoint':all(s['distance_to_endpoint']<=5 if s['stratum']=='boundary' else s['distance_to_endpoint']>10 for s in samples),
 'only_same_step_cf_kinds':all(a['kind'] in ['arm','object','motion'] for s in samples for a in s['alternatives']),
 'hammer_fallback_label':all(s['source']=='TRAIN_EXPERT_CACHE_FALLBACK_NOT_HELDOUT' for s in samples if s['task']=='beat_block_hammer'),
 'held8_not_claimed_complete':panel['held8'].startswith('INPUT_MISSING_RGB'),
 'all_five_local_checkpoints':all(p.checkpoint(m).is_dir() for m in p.MODELS),
}
fixture=[dict(sample_id=i,kind='arm',stratum=g,l2=v,rms=v) for i,g,v in [('a','boundary',1),('a','boundary',3),('b','boundary',4),('c','mid',0)]]
a=p.aggregate(fixture)['arm'];checks['mean_each_frame_then_stratum']=a['numerator_mean_l2']==3 and a['boundary']['frames']==2
checks['zero_denominator_not_nan']=a['ratio'] is None
before=hashlib.sha256((H/'PANEL.json').read_bytes()).hexdigest();p.freeze(H/'PANEL.json',panel);checks['frozen_panel_unchanged']=before==hashlib.sha256((H/'PANEL.json').read_bytes()).hexdigest()
assert all(checks.values()),checks
p.put(H/'CPU_CHECK.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,status='PASS',gpu_started=False,inference_started=False))
print(json.dumps(checks))
