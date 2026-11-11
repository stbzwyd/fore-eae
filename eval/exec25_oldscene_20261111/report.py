"""Report paired core8 results without changing evaluation or triggering more work."""
import hashlib,json,random,time
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/exec25_oldscene_20261111';OLD=E/'validation/scaleup50_reuse_20261110'
MODELS=('B0','expanded_plain','expanded_bn')
def read(p):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return {}
def atomic(p,d):
 import os
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.partial');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def pair(a,b,keys):
 keys=sorted(keys);n=len(keys)
 if not n:return dict(n=0)
 vals={t:[int(a[k]['success'])-int(b[k]['success']) for k in keys if k[0]==t] for t in sorted({k[0] for k in keys})}
 rng=random.Random(20261111);boots=[]
 for _ in range(5000):boots.append(100*sum(sum(rng.choices(v,k=len(v))) for v in vals.values())/n)
 boots.sort();diff=[int(a[k]['success'])-int(b[k]['success']) for k in keys]
 return dict(n=n,a_successes=sum(a[k]['success'] for k in keys),b_successes=sum(b[k]['success'] for k in keys),wins=diff.count(1),losses=diff.count(-1),ties=diff.count(0),delta_pp=100*sum(diff)/n,ci95_pp=[boots[125],boots[4874]],bootstrap='5000 resamples within each fixed task, paired scene rows; no independent training-seed claim')
def collect():
 m=read(W/'MANIFEST.json');tasks=sorted({j['task'] for j in m['jobs']});new={model:{} for model in MODELS};old={model:{} for model in MODELS};sources=[]
 for j in m['jobs']:
  s=read(Path(j['summary']))
  for r in s.get('rows',[]):new[j['model']][(r['task'],r['episode'])]=r
  sources.append(dict(path=j['summary'],episodes=s.get('episodes',0),complete=s.get('complete',False)))
 c=read(Path(read(Path(m['jobs'][0]['descriptor']))['historical_contract']))
 base=Path(m['jobs'][0]['checkpoint']).parents[3]/'evaluation/checkpoint030000_all50/summary.json'
 # Follow the registered source contract, avoiding checkpoint-directory assumptions.
 base=Path(read(Path(m['jobs'][0]['descriptor']))['historical_contract']).parent/'summary.json'
 for r in read(base).get('rows',[]):
  if r['task'] in tasks:old['B0'][(r['task'],r['episode'])]=r
 for model in MODELS[1:]:
  for task in tasks:
   for r in read(OLD/'results'/model/task/'summary.json').get('rows',[]):old[model][(task,r['episode'])]=r
 common=set.intersection(*(set(new[x]) for x in MODELS));allkeys={(task,ep) for task in tasks for ep in range(20)};oldkeys=set.intersection(*(set(old[x]) for x in MODELS))
 for k in common:
  assert len({new[x][k]['seed'] for x in MODELS})==1
  if k in oldkeys:assert len({new[x][k]['seed'] for x in MODELS}|{old[x][k]['seed'] for x in MODELS})==1
 complete=common==allkeys
 terminal={j['name']:read(W/'jobs'/j['name']/'TERMINAL.json') for j in m['jobs']}
 terminal_counts=dict(Counter(x.get('status','NOT_TERMINAL') for x in terminal.values()))
 all_terminal=all(x.get('status') in ('COMPLETE','FAILED','PAUSED_BY_USER','STOPPED_BY_USER') for x in terminal.values())
 if complete or all_terminal:
  for source in sources:
   path=Path(source['path'])
   if path.exists():source['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
 report=dict(time=time.time(),updated_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),terminal_counts=terminal_counts,terminal_errors={k:v for k,v in terminal.items() if v.get('status') in ('FAILED','PAUSED_BY_USER','STOPPED_BY_USER')},all_jobs_terminal=all_terminal,complete=complete,registered_episodes=480,completed={model:len(new[model]) for model in MODELS},common_episodes=len(common),expected_common=160,
  historical_execute50=dict(common_episodes=len(oldkeys),successes={model:sum(old[model][k]['success'] for k in oldkeys) for model in MODELS},bn_vs_plain=pair(old['expanded_bn'],old['expanded_plain'],oldkeys)),
  execute25=dict(successes={model:sum(new[model][k]['success'] for k in common) for model in MODELS},bn_vs_plain=pair(new['expanded_bn'],new['expanded_plain'],common),bn_vs_B0=pair(new['expanded_bn'],new['B0'],common)),
  by_task=[dict(task=t,n=sum(k[0]==t for k in common),execute25={model:sum(new[model][k]['success'] for k in common if k[0]==t) for model in MODELS},execute50={model:sum(old[model][k]['success'] for k in oldkeys if k[0]==t) for model in MODELS},old_n=sum(k[0]==t for k in oldkeys)) for t in tasks],
  source_summaries=sources,scope='Same old scenes, checkpoint and native episode limits; only execute50 to25. No training; x100 remains paused until review.')
 if complete:
  delta=report['execute25']['bn_vs_plain']['wins']-report['execute25']['bn_vs_plain']['losses']
  report['registered_decision_band']='BN_GAIN_AT_LEAST_8' if delta>=8 else ('WITHIN_PLUS_MINUS_4' if abs(delta)<=4 else 'OTHER_OBSERVED_DIFFERENCE')
  report['followup']='Await Claude/user interpretation; never auto-launch x100.'
 if complete or all_terminal:
  final_path=W/('FINAL_READY.json' if complete else 'FAILED_TERMINAL.json')
  if not final_path.exists():atomic(final_path,dict(status='FINAL_READY' if complete else 'FAILED_TERMINAL',completed_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),report=str(W/'REPORT.json'),common_episodes=len(common),terminal_counts=terminal_counts,source_summaries=sources))
 atomic(W/'REPORT.json',report)
 lines=['# Execute25 old-scene diagnostic','',f'Complete: {complete}; shared scenes {len(common)}/160; completed per model '+', '.join(f'{k}={len(v)}' for k,v in new.items()),'', '| task | common n | B0 execute25 | plain execute25 | bn execute25 | B0 / plain / bn execute50 |','|---|---:|---:|---:|---:|---|']
 for r in report['by_task']:lines.append('| '+r['task']+' | '+str(r['n'])+' | '+' | '.join(str(r['execute25'][x]) for x in MODELS)+' | '+' / '.join(str(r['execute50'][x]) for x in MODELS)+' / '+str(r['old_n'])+' |')
 lines+=['','Paired execute25 bn−plain: '+json.dumps(report['execute25']['bn_vs_plain']), '','Paired execute25 bn−B0: '+json.dumps(report['execute25']['bn_vs_B0']),'',report['scope']]
 (W/'REPORT.md').write_text('\n'.join(lines)+'\n')
 if complete or all_terminal:
  files=[dict(path=str(W/name),sha256=hashlib.sha256((W/name).read_bytes()).hexdigest()) for name in ('REPORT.json','REPORT.md')]
  atomic(W/'PUBLISH_FILES.json',dict(status='READY_FOR_EXPLICIT_PUBLICATION',complete=complete,files=files))
  atomic(W/'FINAL_REPORT_READY.json',dict(status='COMPLETE' if complete else 'FAILED_TERMINAL',completed_beijing=read(W/('FINAL_READY.json' if complete else 'FAILED_TERMINAL.json'))['completed_beijing'],files=files,automatic_git_push=False,automatic_chat_notification=False))
 return report
if __name__=='__main__':
 r=collect();print(json.dumps({k:r[k] for k in ('complete','completed','common_episodes')}))
