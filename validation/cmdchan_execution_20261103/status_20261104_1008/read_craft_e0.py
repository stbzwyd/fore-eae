import sys,json,datetime
from pathlib import Path
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');sys.path.insert(0,str(E/'eval'))
import e0_v11 as e0
import six_panel_report_20261027_r2 as six
th=e0.calibration();expert=e0.expert_outcomes([e0.EXPERT_RUN]);p90={k:v['p90'] for k,v in th['tasks'].items()};out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'COMPLETE_E0','machine':'H20-4','batch':'h20_craft_dev_20261101','repeats':[]}
for rep in (0,1):
 names=[f'craftdev_20261101_{m}_e0_r{rep}' for m in ('fm42','obj14_full_9000','obj14_control_4000')];loaded=[e0.load(n,expert,p90) for n in names];arms=[x[0] for x in loaded]
 scenes=set.intersection(*[{k[:2] for k in a} for a in arms]);arms=[{k:v for k,v in a.items() if k[:2] in scenes} for a in arms]
 detail=e0.build_report(names,arms,[x[1] for x in loaded],th,False);kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
 panels={label:six.named_stats(detail['cells'].get(cell),names) for label,cell in six.FIELDS.items()}
 rem=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push']
 panels['remaining_motion']=six.named_stats(e0.paired_stats(rem,arms,lambda r:r['motion_follow']),names)
 panels['all_motion']=six.named_stats(detail['cells'].get('motion/judged_follow'),names)
 triple={}
 for pair in sorted({arms[0][k]['motion_pair'] for k in kept if k[3]=='motion'}):
  keys=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']==pair and all(a[k]['motion_follow'] is not None for a in arms)]
  triple[pair]={}
  for n,a in zip(names,arms):
   follow=sum(bool(a[k]['motion_follow']) for k in keys);old=sum(not a[k]['motion_follow'] and a[k]['success'] for k in keys)
   triple[pair][n]={'n':len(keys),'follow':follow,'original_only':old,'neither':len(keys)-follow-old}
 out['repeats'].append({'rep':rep,'names':names,'common_scenes':sorted(scenes),'panels':panels,'motion_three_way':triple,'excluded_trivial':detail['excluded_trivial'],'diagnostics':detail['diagnostics']})
print(json.dumps(out,ensure_ascii=False))
