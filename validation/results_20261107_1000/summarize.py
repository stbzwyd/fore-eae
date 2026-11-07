from pathlib import Path
import json,sys,datetime
E=Path(__file__).resolve().parents[2];W=Path(__file__).resolve().parent;sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
import six_panel_report_20261027_r2 as six
th=e.calibration();ex=e.expert_outcomes([e.EXPERT_RUN]);p90={t:v['p90'] for t,v in th['tasks'].items()}
base={'P':E/'eval/results/a100pilot_20261105_p_e0_r0','bn4000':E/'validation/bn42_confirm_20261105/runtime/results/bn42confirm_20261105_e0_r0'}
output={}
for rep in [0,1]:
 roots={**base,'bn9000':E/f'validation/bn42_continue_20261106/eval_runtime/results/bnext_20261106_9000_e0_r{rep}'}
 loaded=[e.load(str(p),ex,p90) for p in roots.values()];names=list(roots);arms=[x[0] for x in loaded];r=e.build_report(names,arms,[x[1] for x in loaded],th,False)
 kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
 panels={lab:six.named_stats(r['cells'].get(cell),names) for lab,cell in six.FIELDS.items()}
 for label,predicate in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:panels[label]=six.named_stats(e.paired_stats([k for k in kept if predicate(k)],arms,lambda x:x['motion_follow']),names)
 output[str(rep)]=dict(panels=panels,roots={k:str(v) for k,v in roots.items()},by_pair={c.split('/')[1]:six.named_stats(v,names) for c,v in r['cells'].items() if c.startswith('motion/') and c.endswith('/judged_follow') and len(c.split('/'))==3},diagnostics=r['diagnostics'])
 print('REP',rep,flush=True)
 for k,v in panels.items():print(k,v['n'],v['successes'],flush=True)
 for k,v in output[str(rep)]['by_pair'].items():print('PAIR',k,v['n'],v['successes'],flush=True)
(W/'BN9000_E0.json').write_text(json.dumps(output,indent=2)+'\n')
