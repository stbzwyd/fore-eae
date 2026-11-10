from pathlib import Path
import importlib.util,json,datetime
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');D=E/'validation/results_20261110_0945';W=E/'validation/p_continue_20261107'
s=importlib.util.spec_from_file_location('existing_p_report',E/'eval/p_continue_20261107/report.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
expert=r.e.expert_outcomes([r.e.EXPERT_RUN]);th=r.e.calibration();out=[]
for rep in [0,1]:
 roots={'expanded_plain':W/'results/expanded_plain_core'/f'expandedplain_20261109_e0_r{rep}','expanded_bn':W/'results/expanded_core'/f'expandedbn_20261108_e0_r{rep}'}
 d=r.e0_panels(roots,expert,th);d['replicate']=rep;d['same_training_seed42']=True;d['contrast_expanded_bn_vs_expanded_plain']=d.pop('contrast_bn9000_vs_P9000');out.append(d)
 (D/f'OLDDEV_R{rep}.json').write_text(json.dumps(d,indent=2)+'\n');print('REPEAT',rep,json.dumps({k:{z:v.get(z) for z in ['n','successes','means']} for k,v in d['panels'].items()}),flush=True)
(D/'OLDDEV_COMPLETE.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),repeats=out,protocol='Existing e0_v11 + six_panel_report; expert feasibility and nontrivial filtering; independent action-noise repeats, not new training seeds'),indent=2)+'\n')
