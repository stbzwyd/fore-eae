import copy,datetime,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];old=H/'manifest.frozen.json';m=json.loads(old.read_text());state=json.loads((H/'runtime/state.json').read_text());panel=E/'eval/e0_expert_panel_20261031_v1';mf=panel/'MANIFEST.json';binding=dict(root=str(panel),manifest=str(mf),manifest_sha256=hashlib.sha256(mf.read_bytes()).hexdigest())
rows=json.loads(mf.read_text())['entries'];bad={(r['task'],r['episode']) for r in rows if r['source_kind']=='fixed_fm43_r0_fill_missing_only'};assert len(bad)==31
new=copy.deepcopy(m);new.update(revision='queue_revision_20261031_r1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_registry=str(old),source_registry_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),scientific_batch_identity='per-job batch_id; original comparisons preserved')
added=[];composites=[];ordinal=0
for j in new['jobs']:
 if j.get('smoke') or j['kind']!='e0':continue
 rec=state['jobs'].get(j['name'],{});exists=bool(rec)
 if exists:
  good_all=j['case']=='fm43' and j['replicate']==0
  view='a100fx_20261031_e0_'+j['case']+'_r'+str(j['replicate']);groups=[]
  legacy_keys=[dict(task=r['task'],episode=r['episode'],expert_sha256=r['target_sha256']) for r in rows if good_all or (r['task'],r['episode']) not in bad]
  groups.append(dict(source_run=j['name'],source_out=j['out'],role='legacy_same_cache',scenes=legacy_keys))
  if not good_all:
   for task,label in [('beat_block_hammer','hammer20'),('blocks_ranking_size','ranking11')]:
    eps=sorted(ep for t,ep in bad if t==task);name=view+'__fix_'+label
    x=copy.deepcopy(j);x.update(name=name,out=str(E/'eval/results'/name),tasks=[task],episodes=eps,expert_panel=binding,protocol_revision='e0_fixed_expert160_20261031_v1',repair_of=j['name'],composite_name=view,schedule_group=0 if j['case'] in ('press43','fm43') else 1,schedule_order=ordinal,port_base=65100)
    ordinal+=1;added.append(x);groups.append(dict(source_run=name,source_out=x['out'],role='fixed31_repair',scenes=[dict(task=r['task'],episode=r['episode'],expert_sha256=r['target_sha256']) for r in rows if r['task']==task and r['episode'] in eps]))
  composites.append(dict(name=view,job_identity={k:j[k] for k in ['batch_id','machine','case','training_seed','checkpoint','service','guidance_scale','replicate']},expert_panel=binding,expected_scenes=160,sources=groups,output=str(E/'eval/results'/view),baseline_fm43r0_entire_original_verified=good_all))
 else:
  x=copy.deepcopy(j);name='a100fx_20261031_e0_'+j['case']+'_r'+str(j['replicate']);x.update(name=name,out=str(E/'eval/results'/name),expert_panel=binding,protocol_revision='e0_fixed_expert160_20261031_v1',supersedes_unstarted=j['name']);added.append(x)
  j.update(queue_disabled=True,disabled_reason='Replaced before launch by explicit fixed160 expert-source job',superseded_by=name)
# Claude 10-30 11:20 approved missing no-drop FM42 CFG1.5 counterpart.
for kind,panelname,rep in [('e0','original',0),('e0','original',1),('e1','original',0),('e1','screen2',0)]:
 template=next(j for j in m['jobs'] if j['case']=='fm43cfg15' and j['kind']==kind and j['panel']==panelname and j['replicate']==rep)
 x=copy.deepcopy(template);base=next(j for j in m['jobs'] if j['case']=='fm42' and not j.get('smoke'));name=('a100fx_20261031_e0_fm42cfg15_r'+str(rep)) if kind=='e0' else ('a100r2add_20261031_e1_fm42cfg15_'+panelname)
 x.update(name=name,out=str(E/'eval/results'/name),case='fm42cfg15',training_seed=42,checkpoint=base['checkpoint'],checkpoint_evidence=base['checkpoint_evidence'],schedule_group=3,schedule_order=0 if kind=='e0' else 1,authorization='claude-check-20261030-1120-a100-batch')
 if kind=='e0':x.update(expert_panel=binding,protocol_revision='e0_fixed_expert160_20261031_v1')
 added.append(x)
new['jobs'].extend(added)
assert len({j['name'] for j in new['jobs']})==len(new['jobs'])
for j in new['jobs']:
 if j['panel']=='main_rest':j.update(schedule_group=100,deferred_by='claude-decision-20261031-four-tweaks')
registry=H/'queue_revision_20261031_r1.json'
with registry.open('x') as f:json.dump(new,f,indent=2);f.write('\n')
plan=dict(schema='e0_composite_plan_20261031_v1',created_utc=new['created_utc'],expert_panel=binding,selection_rule='Reuse only identical expert cache SHA; fixed first FM43r0 fill chosen independently of outcomes; no old results overwritten',composites=composites,future_fixed_full=[j for j in added if j['kind']=='e0' and not j.get('repair_of')],registry=str(registry),registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest())
with (H/'E0_REPAIR_COMPOSITE_PLAN.json').open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
print(json.dumps(dict(registry=str(registry),total_jobs=len(new['jobs']),active_jobs=sum(not j.get('queue_disabled') for j in new['jobs']),new_jobs=len(added),repair_shards=sum('repair_of' in j for j in added),composites=len(composites),pending_fixed_full=len(plan['future_fixed_full']))))
