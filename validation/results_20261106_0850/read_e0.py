import sys,json,pathlib
E=pathlib.Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
import six_panel_report_20261027_r2 as six
th=e.calibration();expert=e.expert_outcomes([e.EXPERT_RUN]);p90={t:v['p90'] for t,v in th['tasks'].items()}
names=['P','bn42'];roots=[E/'eval/results/a100pilot_20261105_p_e0_r0',E/'validation/bn42_confirm_20261105/runtime/results/bn42confirm_20261105_e0_r0']
loaded=[e.load(str(r),expert,p90) for r in roots];arms=[a[0] for a in loaded];r=e.build_report(names,arms,[a[1] for a in loaded],th,False)
kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
panels={label:six.named_stats(r['cells'].get(cell),names) for label,cell in six.FIELDS.items()}
rem=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push'];panels['remaining_motion']=six.named_stats(e.paired_stats(rem,arms,lambda r:r['motion_follow']),names)
panels['all_motion']=six.named_stats(r['cells'].get('motion/judged_follow'),names)
pairs={c.split('/')[1]:six.named_stats(v,names) for c,v in r['cells'].items() if c.startswith('motion/') and c.endswith('/judged_follow') and len(c.split('/'))==3}
out=dict(names=names,roots=list(map(str,roots)),panels=panels,by_pair=pairs,paired=r['paired'],kept=r['kept'],excluded_trivial=r['excluded_trivial'],caption_mismatches=r['paired_caption_or_frames_mismatches'],diagnostics=r['diagnostics'])
p=pathlib.Path(__file__).with_name('P_VS_BN42_E0.json');p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
