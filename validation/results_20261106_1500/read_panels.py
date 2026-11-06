"""Read complete small-data E0 traces; remote C rows reduced without moving trajectories."""
import json,sys,subprocess,shlex,datetime
from pathlib import Path
E=Path(__file__).resolve().parents[2]; W=Path(__file__).resolve().parent
sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
import six_panel_report_20261027_r2 as six
th=e.calibration();expert=e.expert_outcomes([e.EXPERT_RUN]);p90={t:v['p90'] for t,v in th['tasks'].items()}
local={'P':E/'eval/results/a100pilot_20261105_p_e0_r0','bn42':E/'validation/bn42_confirm_20261105/runtime/results/bn42confirm_20261105_e0_r0','S':E/'eval/results/a100pilot_20261106_s_e0_r0_envfix'}
loaded={n:e.load(str(p),expert,p90) for n,p in local.items()}
remote_root='/home/yandong.wang/a100root'+str(E)
remote_code='''import json,sys
from pathlib import Path
E=Path(REMOTE_ROOT);sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
th=e.calibration(); ex=e.expert_outcomes([str(E/'eval/results/s3_cf_official_dev8')]);p90={t:v['p90'] for t,v in th['tasks'].items()}
R=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results')
allrows={}
for rep in [0,1]:
 root=R/f'sep2x2dev_20261105_c_e0_r{rep}_retry3';s=json.loads((root/'summary.json').read_text());assert s['complete'] and s['episodes']==80
 rows,diag=e.load(str(root),ex,p90)
 keys=['row','verb','success','arm','object','trivial','expert','motion_follow','motion_pair','end']
 allrows[str(rep)]={'rows':[[list(k),{f:r[f] for f in keys}] for k,r in rows.items()],'diagnostics':diag,'root':str(root),'summary':s}
print(json.dumps(allrows))
'''.replace('REMOTE_ROOT',repr(remote_root))
cmd=shlex.join(['/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python','-B','-c',remote_code])
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','status','--command',cmd],capture_output=True,text=True,timeout=120)
if r.returncode: raise RuntimeError(r.stderr[-3000:])
remote=json.loads(r.stdout);(W/'C_REDUCED_ROWS.json').write_text(r.stdout)
loaded['C']=({tuple(k):v for k,v in remote['0']['rows']},remote['0']['diagnostics'])
names=['P','bn42','C','S'];arms=[loaded[n][0] for n in names]
r=e.build_report(names,arms,[loaded[n][1] for n in names],th,False)
assert not r['paired_caption_or_frames_mismatches']
kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
panels={lab:six.named_stats(r['cells'].get(cell),names) for lab,cell in six.FIELDS.items()}
for lab,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:
 panels[lab]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda r:r['motion_follow']),names)
pairs={c.split('/')[1]:six.named_stats(v,names) for c,v in r['cells'].items() if c.startswith('motion/') and c.endswith('/judged_follow') and len(c.split('/'))==3}
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'names':names,'panels':panels,'by_pair':pairs,'diagnostics':r['diagnostics'],'paired':r['paired'],'excluded_trivial':r['excluded_trivial'],'roots':{**{n:str(p) for n,p in local.items()},'C':remote['0']['root']},'machine':{'P':'A100-3','bn42':'A100-2','C':'H20-4','S':'A100-3'},'repeat':'E0 noise replicate0; single training seed42; remote C reduced rows computed with existing E0 v1.1'}
(W/'FOUR_MODELS_E0.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:dict(n=v['n'],successes=v['successes'],delta=v['delta_vs_first'],ci=v['delta_ci95']) for k,v in panels.items()}))
print('BY_PAIR',json.dumps({k:dict(n=v['n'],successes=v['successes']) for k,v in pairs.items()}))
