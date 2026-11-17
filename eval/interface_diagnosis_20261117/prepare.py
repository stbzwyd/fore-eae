"""Freeze explanatory predictions and enumerate every paired discordance."""
from diag_common import *
import hashlib,csv
W.mkdir(parents=True,exist_ok=True)
probe=dict(tasks=TASKS,models=['expanded_plain','expanded_bn'],episodes=list(range(30)),fractions=[0,.25,.5],representations=['plain_prefix','bn_state32','bn_skill32','bn_all64'],decoder='CPU ridge regression / one-hot ridge linear classifier; model weights frozen',features='last-layer hidden output, fixed CountSketch to 1024 and 4096 dims; compare equal decoder capacity; final K/V is multi-layer so a negative last-layer probe is not proof of information absence',split='5 outer folds by episode modulo5 across all frames and tasks; next fold validation; remaining3 train; alpha selected only on validation',alphas=[.01,.1,1,10,100,1000],position_targets='world xyz per canonical object; report cm Euclidean error per object and fraction; block1/2/3 = expert red/green/blue order; bottles are simultaneous so do not call them first/second manipulation',identity_targets='color / model ID of spatial left-to-right slots; report varying classes only; fixed identity slots not scored',baseline='train-set mean position / majority class; shuffled train-label control; object-slot identity constant and language-correlated labels explicitly flagged',prediction='bn_state error gap to plain is larger for block2/3 than block1; also test bn_all64; if combined is preserved reject lost-across-interface explanation',failure_cases='poor plain decoding or shuffle parity makes probe inconclusive; no inference of zero information from linear failure',no_repair_training=True,created=now())
if not (W/'PLAN.json').exists():atomic(W/'PLAN.json',probe)
m=read(E/'validation/bigdiff_rep1_20261116/MANIFEST.json');cases=[];errors=[]
for task in TASKS+['click_bell','place_cans_plasticbox']:
 rows={}
 for model in ['expanded_plain','expanded_bn']:
  j=next(j for j in m['jobs']+m['reused'] if j['task']==task and j['model']==model)
  try:rows[model]={r['episode']:r for r in read(j['summary'])['rows']}
  except OSError:errors.append(dict(task=task,model=model,missing=j['summary']))
 if len(rows)!=2:continue
 a,b=rows.values()
 for ep in sorted(a.keys()&b.keys()):
  assert a[ep]['seed']==b[ep]['seed']
  if bool(a[ep]['success'])==bool(b[ep]['success']):continue
  key=f'{task}__{ep:03d}'
  case=dict(id=key,task=task,episode=ep,seed=a[ep]['seed'],replicate=1,direction='bn_wins' if b[ep]['success'] else 'plain_wins',sources={k:dict(result=v[ep]['path'],video=str(Path(v[ep]['path']).with_name('evaluation.mp4')),steps=v[ep]['steps']) for k,v in rows.items()})
  cases.append(case)
  label=W/'annotations'/f'{key}.json'
  if not label.exists():atomic(label,dict(case_id=key,status='UNREVIEWED',category=None,first_wrong_action_index=None,earliest_uncertain_action_index=None,latest_confirmed_action_index=None,evidence=None,reviewer=None))
atomic(W/'CASES.json',dict(utc=now(),cases=cases,missing=errors,scope='all rep1 discordances in four declines and two gains; retain both directions',expected_discordances=235))
counts={t:{d:sum(c['task']==t and c['direction']==d for c in cases) for d in ['plain_wins','bn_wins']} for t in TASKS+['click_bell','place_cans_plasticbox']}
atomic(W/'CASE_COUNTS.json',dict(counts=counts,indexed=len(cases),expected=235,missing=errors))
print(json.dumps(dict(indexed=len(cases),missing=errors),ensure_ascii=False))
