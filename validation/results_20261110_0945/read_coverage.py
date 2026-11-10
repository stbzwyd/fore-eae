import sys,json,pathlib,importlib.util,concurrent.futures,datetime
E=pathlib.Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');D=E/'validation/results_20261110_0945'
sys.path[:0]=[str(E/'eval')]
sp=importlib.util.spec_from_file_location('held_frozen',E/'eval/unseen_e0_20261106/report.py');h=importlib.util.module_from_spec(sp);sp.loader.exec_module(h)
e,six=h.e,h.six
W=E/'validation/coverage_20261109';manifest=json.loads((W/'MANIFEST.json').read_text());tasks=json.loads((E/'validation/scaleup_20261104/EVAL_PLAN.json').read_text())['cf_unseen_tasks8'];models=['curve4_20261109_plain_s42','curveall_20261109_plain_s42'];idx={j['name']:j for j in manifest['jobs']}
def root(n,t,r):return pathlib.Path(idx[f'{n}__held8_{t}_r{r}']['summary']).parent
def done(n,t,r):
 p=root(n,t,r)/'summary.json';return p.exists() and json.loads(p.read_text()).get('complete',False)
common=[t for t in tasks if all(done(n,t,r) for n in models for r in [0,1])]
th=h.calibration(tasks);p90={t:v['p90'] for t,v in th['tasks'].items()};expert={}
for t in tasks:
 for p in (h.W/'feasibility'/t).glob('*/episode*/result.json'):
  z=json.loads(p.read_text())
  for row in z.get('rows',[]):
   if row['kind'] in ['arm','object']:expert[z['task'],z['episode'],row['step'],row['caption']]=h.cf_expert_report.outcome(row)
def load(x):
 n,t,r=x; a,d=e.load(str(root(n,t,r)),expert,p90);return x,(a,d)
keys=[(n,t,r) for n in models for r in [0,1] for t in (tasks if n==models[0] else common)]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:loaded=dict(pool.map(load,keys))
def report(names,ts,rep):
 arms=[];diags=[]
 for n in names:
  a={};dd=[]
  for t in ts:
   rr,dg=loaded[n,t,rep];a.update(rr);dd.append(dg)
  arms.append(a);diags.append({'task_diagnostics':dd})
 full=e.build_report(names,arms,diags,th,False)
 if full['paired_caption_or_frames_mismatches']:raise RuntimeError('caption mismatch')
 kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
 panels={lab:six.named_stats(full['cells'].get(cell),names) for lab,cell in six.FIELDS.items()}
 for lab,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:panels[lab]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda x:x['motion_follow']),names)
 return {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'COMPLETE' if len(ts)==8 else 'PARTIAL_MATCHED_COMPLETE_TASKS','tasks':ts,'scenes':20*len(ts),'noise_replicate':rep,'training_seed':42,'models':names,'panels':panels,'diagnostics':diags,'expert_feasible_and_nontrivial':True,'no_partial_task_included':True}
for rep in [0,1]:
 for label,names,ts in [('CURVE4_HELD8',[models[0]],tasks),('CURVEALL_VS_CURVE4_MATCHED7',models,common)]:
  d=report(names,ts,rep);p=D/f'{label}_R{rep}.json';p.write_text(json.dumps(d,indent=2)+'\n');print(p.name,{k:(v['n'],v.get('successes')) for k,v in d['panels'].items()},flush=True)
