"""Direct expanded BN versus plain contrasts; original E0 v1.1 metrics and bootstrap."""
from pathlib import Path
import importlib.util,json,sys
E=Path(__file__).resolve().parents[2];W=E/'validation/results_20261109_1000';U=E/'validation/unseen_e0_20261106'
sys.path[:0]=[str(E/'eval'),str(E/'validation/scaleup_20261104')]
import e0_v11 as e,cf_expert_report,six_panel_report_20261027_r2 as six
full=json.loads((W/'r0_eab1dfcef033_FULL.json').read_text());th=full['calibration'];p90={t:v['p90']for t,v in th['tasks'].items()};tasks=json.loads((W/'HELD8_R0.json').read_text())['tasks'];expert={}
for t in tasks:
 for p in(U/'feasibility'/t).glob('*/episode*/result.json'):
  r=json.loads(p.read_text())
  for row in r.get('rows',[]):
   if row['kind']in['arm','object']:expert[r['task'],r['episode'],row['step'],row['caption']]=cf_expert_report.outcome(row)
for rep in[0,1]:
 arms=[];diags=[];names=['expanded_plain','expanded_bn']
 for name in names:
  rows={};dg=[]
  for t in tasks:
   a,d=e.load(str(U/'results'/f'unseen1106_{name}_{t}_r{rep}'),expert,p90);rows.update(a);dg.append(d)
  arms.append(rows);diags.append(dict(task_diagnostics=dg))
 report=e.build_report(names,arms,diags,th,False)
 kept=[k for k in sorted(set(arms[0])&set(arms[1]))if not any(a[k]['trivial']for a in arms)]
 panels={lab:six.named_stats(report['cells'].get(cell),names)for lab,cell in six.FIELDS.items()}
 for lab,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion'and arms[0][k]['motion_pair']!='grasp->push')]:panels[lab]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda r:r['motion_follow']),names)
 out=dict(status='COMPLETE',replicate=rep,tasks=tasks,names=names,panels=panels,cells=report['cells'],statistics=report['statistics'])
 p=W/f'EXPANDED_DIRECT_R{rep}.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(rep=rep,panels={k:dict(n=v['n'],successes=v['successes'],delta=v['delta_vs_first']['expanded_bn'],ci=v['delta_ci95']['expanded_bn'],wins_losses=v['wins_losses']['expanded_bn'],p=v['sign_p']['expanded_bn'])for k,v in panels.items()})),flush=True)
