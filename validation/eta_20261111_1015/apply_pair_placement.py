"""Move only pairs never started on busy A100-3; no experiment descriptor edits."""
import datetime,fcntl,hashlib,json,importlib.util,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2];W=E/'validation/scaleup50_reuse_20261110';O=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
jobs=read(W/'MANIFEST.json')['jobs'];selected=[j for j in jobs if j['assigned_host']=='a100-3'];assert len(selected)==32
locks=[]
for j in selected:
 d=W/'jobs'/j['name'];d.mkdir(exist_ok=True);h=(d/'job.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
 assert not list(d.glob('attempt*/STARTED.json')) and not (d/'TERMINAL.json').exists(),j['name']
manifest_sha=sha(W/'MANIFEST.json');descriptors={j['name']:sha(Path(j['descriptor'])) for j in selected}
tasks={j['task'] for j in selected};assert len(tasks)==16
# Weight new placement by future slot capacity (R1 keeps priority); avoid waiting for A100-3.
old=read(O/'HIST50_ETA_INPUTS.json');load={h:old['allocated_host_gpu_hours'][h] for h in ('a100-1','a100-2')};slots={'a100-1':8,'a100-2':6}
baseline=read(W/'BASELINE_REUSE.json');hours={t:sum(read(Path(r['result_path']))['elapsed_s'] for r in baseline['rows'] if r['task']==t)/3600 for t in tasks}
entries={}
for task in sorted(tasks,key=lambda x:-hours[x]):
 host=min(load,key=lambda h:load[h]/slots[h]);pair=[j for j in selected if j['task']==task];assert len(pair)==2
 entries[task]=dict(original_host='a100-3',assigned_host=host,jobs=[j['name'] for j in pair],both_never_started=True,
   original_descriptor_sha256={j['name']:descriptors[j['name']] for j in pair})
 load[host]+=hours[task]*2
value=dict(status='PAIRED_RUNTIME_PLACEMENT_ACTIVE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason='A100-3 occupied by other users; use already authorized free A100 resources',
 original_manifest_sha256=manifest_sha,tasks=entries,immutable_descriptors_preserved=True,placement_frozen_for_both_models_after_first_start=True,
 planning_slot_weights=slots,planning_old_protocol_gpu_hours_after=load,scientific_protocol_changed=False)
p=W/'PAIR_PLACEMENT_20261111.json';assert not p.exists();tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
spec=importlib.util.spec_from_file_location('routing',E/'eval/coverage_20261109/dispatch_policy_20261110.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
for task in tasks:
 pair=[j for j in selected if j['task']==task];assert len({d.target_host(j) for j in pair})==1 and d.target_host(pair[0]) in ('a100-1','a100-2')
assert sha(W/'MANIFEST.json')==manifest_sha and all(sha(Path(j['descriptor']))==descriptors[j['name']] for j in selected)
for j in jobs:
 if j not in selected:assert d.target_host(j)==j['assigned_host']
r=dict(status='PASS_AND_REGISTERED',checks=['32_unstarted_jobs_remain_16_same_host_pairs_with_unchanged_descriptors'],jobs=32,tasks=16,host_tasks={h:sum(v['assigned_host']==h for v in entries.values()) for h in slots},gpu_signals=0,manifest_sha256=manifest_sha,overlay_sha256=sha(p))
(O/'PAIR_PLACEMENT_CHECK.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
