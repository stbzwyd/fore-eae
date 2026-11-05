"""Read-only s43 matched E0/E1 report. --aux9000 selects complete rep0 only.

Derived from 20261104 read_aux03_e0.py; judges, filtering, paired stats unchanged.
"""
import datetime
import hashlib
import json
from pathlib import Path
import sys

E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
sys.path.insert(0,str(E/'eval'))
import e0_v11 as e0
import six_panel_report_20261027_r2 as six

AUX9000 = '--aux9000' in sys.argv[1:]
MODELS = ('fm42','obj14_control_4000','obj14_aux03_9000') if AUX9000 else ('fm42','control42','control43')
RUN_PREFIX = 'craftdev_20261101_' if AUX9000 else 'bnsdev_20261104_bns43_'
REPS = (0,) if AUX9000 else (0,1)
BATCH = 'h20_craft_dev_20261101_aux9000_rep0_partial_confirmation' if AUX9000 else 'h20_bottleneck_s43_confirmation_20261104'
PROVENANCE={}
def read(p,default=None):
    p=Path(p)
    if not p.is_file():return default
    b=p.read_bytes();PROVENANCE[str(p)]=hashlib.sha256(b).hexdigest()
    return json.loads(b)
def stat(keys,arms,getter,names):
    return six.named_stats(e0.paired_stats(keys,arms,getter),names)
def aggregate(reps,field):
    labels=sorted(set().union(*(set(r[field]) for r in reps)))
    result={}
    for label in labels:
        n=sum(r[field].get(label,{}).get('n',0) for r in reps)
        counts=[sum(r[field].get(label,{}).get('successes',{}).get(r['names'][i],0) for r in reps) for i in range(3)]
        result[label]={'n_repeated_observations':n,'successes':dict(zip(MODELS,counts)),
                       'delta_pp_vs_fm42':{m:100*(c-counts[0])/n if n else None for m,c in zip(MODELS,counts)},
                       'rep_delta_counts':{m:[r[field].get(label,{}).get('successes',{}).get(r['names'][i],0)-r[field].get(label,{}).get('successes',{}).get(r['names'][0],0) for r in reps] for i,m in enumerate(MODELS)}}
    return result

def e0_report():
    cal=e0.OUT/'b0_grasp_p90.json'
    if not cal.is_file():return {'status':'MISSING_EXISTING_CALIBRATION'}
    th=read(cal);expert=e0.expert_outcomes([e0.EXPERT_RUN]);p90={t:v['p90'] for t,v in th['tasks'].items()}
    reports=[];pooled_arms=[{} for _ in MODELS];pool_keys={};pool_getters={}
    for rep in REPS:
        names=[f'{RUN_PREFIX}{m}_e0_r{rep}' for m in MODELS]
        roots=[E/'eval/results'/n for n in names];summaries=[read(p/'summary.json',{}) for p in roots]
        specs=[read(p/'spec.json',{}) for p in roots]
        for root in roots:
            for f in ('EXPERT_PANEL_BINDING.json','BATCH_LAUNCH.json'):read(root/f,{})
            for f in root.glob('*/episode*/result.json'):read(f,{})
        mismatched_fields=[f for f in ('tasks','episodes','execute','replicate') if any(s.get(f)!=specs[0].get(f) for s in specs[1:])]
        if mismatched_fields:raise ValueError('E0 protocol differs: '+str(mismatched_fields))
        loaded=[e0.load(n,expert,p90) for n in names];arms=[x[0] for x in loaded]
        common=set.intersection(*(set(a) for a in arms));kept=[k for k in sorted(common) if not any(a[k]['trivial'] for a in arms)]
        detail=e0.build_report(names,arms,[x[1] for x in loaded],th,False)
        if detail['paired_caption_or_frames_mismatches']:raise ValueError('Paired captions/frames differ')
        panels={label:six.named_stats(detail['cells'].get(cell),names) for label,cell in six.FIELDS.items()}
        rem=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push']
        panels['remaining_motion']=stat(rem,arms,lambda r:r['motion_follow'],names)
        panels['all_motion']=six.named_stats(detail['cells'].get('motion/judged_follow'),names)
        by_pair={c.split('/')[1]:six.named_stats(v,names) for c,v in detail['cells'].items() if c.startswith('motion/') and c.endswith('/judged_follow') and len(c.split('/'))==3}
        triples={}
        for pair in sorted({arms[0][k]['motion_pair'] for k in kept if k[3]=='motion'}):
            keys=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']==pair and all(a[k]['motion_follow'] is not None for a in arms)]
            triples[pair]={}
            for n,a in zip(names,arms):
                f=sum(bool(a[k]['motion_follow']) for k in keys);o=sum(not a[k]['motion_follow'] and a[k]['success'] for k in keys)
                triples[pair][n]={'n':len(keys),'follow':f,'original_only':o,'neither':len(keys)-f-o,'both':sum(bool(a[k]['motion_follow'] and a[k]['success']) for k in keys)}
        closekeys=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']=='release->close' and all(a[k]['motion_follow'] is not None and (k[0],k[1],k[2],'step') in a and not a[(k[0],k[1],k[2],'step')]['trivial'] for a in arms)]
        close={}
        for n,a in zip(names,arms):
            close[n]={'n':len(closekeys),'new_close_proxy':sum(bool(a[k]['motion_follow']) for k in closekeys),'original_release_step':sum(bool(a[(k[0],k[1],k[2],'step')]['success']) for k in closekeys),'both_commands_correct_proxy':sum(bool(a[k]['motion_follow'] and a[(k[0],k[1],k[2],'step')]['success']) for k in closekeys)}
        # Pool repeated rows while retaining original task/episode as bootstrap cluster.
        for i,a in enumerate(arms):pooled_arms[i].update({(*k,rep):v for k,v in a.items()})
        selections={
          'arm':([k for k in kept if k[3]=='arm' and all(a[k]['expert']=='followed' for a in arms)],lambda r:r['arm']),
          'object_endpoint':([k for k in kept if k[3]=='object' and all(a[k]['expert']=='followed' and a[k]['end'] for a in arms)],lambda r:r['end'].get('nearer')),
          'grasp_push':([k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']=='grasp->push'],lambda r:r['motion_follow']),
          'remaining_motion':(rem,lambda r:r['motion_follow']),
          'all_motion':([k for k in kept if k[3]=='motion'],lambda r:r['motion_follow']),
          'step':([k for k in kept if k[3]=='step'],lambda r:r['success'])}
        for label,(keys,getter) in selections.items():pool_keys.setdefault(label,[]).extend([(*k,rep) for k in keys]);pool_getters[label]=getter
        reports.append({'rep':rep,'names':names,'status':'COMPLETE' if all(s.get('complete') and s.get('episodes')==s.get('expected')==80 for s in summaries) else 'PARTIAL','progress':dict(zip(names,summaries)),
                        'common_scenes':sorted({k[:2] for k in common}),'panels':panels,'motion_by_pair':by_pair,'motion_three_way':triples,'release_close_dual_command':close,
                        'paired':detail['paired'],'kept':detail['kept'],'excluded_trivial':detail['excluded_trivial'],'diagnostics':detail['diagnostics']})
    pooled={label:stat(keys,pooled_arms,pool_getters[label],MODELS) for label,keys in pool_keys.items()}
    return {'status':'COMPLETE' if all(r['status']=='COMPLETE' for r in reports) else 'PARTIAL','repeats':reports,'combined':aggregate(reports,'panels'),'combined_motion_pairs':aggregate(reports,'motion_by_pair'),
            'pooled_scene_cluster_stats':pooled,'note':('Aux9000 rep0 only; same matched80 dev scenes, training seed42. Confirmation across repeat1 is pending.' if AUX9000 else 'Same80 dev scenes repeated with two evaluation noises; FM42, bottleneck42 and bottleneck43. Pooled CIs cluster repeats by original(task,episode), not160 independent scenes. Frozen E0 proxy judges retained.')}

def e1_report():
    names=[f'{RUN_PREFIX}{m}_e1_r0' for m in MODELS];maps=[];progress={};specs=[]
    for n in names:
        root=E/'eval/results'/n;sm=read(root/'summary.json',{});specs.append(read(root/'spec.json',{}));rows={};incomplete=[]
        for p in sorted(root.glob('*/episode*/result.json')):
            row=read(p);key=(row['task'],row['episode'])
            if row.get('complete') is not True:incomplete.append(key);continue
            if key in rows:raise ValueError('Duplicate E1 scene: '+str(key))
            rows[key]=row
        maps.append(rows);progress[n]={'summary':sm,'completed_rows':len(rows),'successes_in_own_completed':sum(bool(r['success']) for r in rows.values()),'incomplete_rows':incomplete}
    keys=sorted(set.intersection(*(set(a) for a in maps)))
    mismatches=[]
    for key in keys:
        for f in ('seed','language','execute','variant','replicate'):
            if any(a[key].get(f)!=maps[0][key].get(f) for a in maps[1:]):mismatches.append([list(key),f])
    if mismatches:raise ValueError('E1 matched protocol differs: '+str(mismatches[:8]))
    stats=stat(keys,maps,lambda r:bool(r['success']),names)
    by_task={t:stat([k for k in keys if k[0]==t],maps,lambda r:bool(r['success']),names) for t in sorted({k[0] for k in keys})}
    complete=all(v['summary'].get('complete') and v['completed_rows']==160 for v in progress.values())
    return {'status':'COMPLETE' if complete else 'PARTIAL','names':names,'progress':progress,'common_completed_scenes':keys,'paired_stats':stats,'by_task':by_task,'note':'Partial comparison uses only three-model intersection of complete scenes; own completed totals are progress only. Standard whole task, screen2 episodes20..39.'}

result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'machine':'H20-4','batch':BATCH,'e0':e0_report(),'e1':None if AUX9000 else e1_report(),'source_sha256':PROVENANCE}
for p in (Path(e0.__file__),Path(six.__file__)):result['source_sha256'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(result,ensure_ascii=False,allow_nan=False))
