"""Same E0 predicates/statistics, hard-dev8 labels; matched hard E1 summary."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
E=HERE.parents[1]
SCALE=E/'validation/scaleup_20261104'
sys.path[:0]=[str(SCALE),str(E/'eval')]
MODELS=['fm42','bottleneck42']


def read(path):return json.loads(Path(path).read_text())


def hard_cohorts(plan,exposure,names):
    tasks=plan['tasks50'];groups={'hard_dev8':tasks}
    groups.update({'hard_task/'+task:[task] for task in tasks})
    for name in names:
        seen=exposure['models'][name].get('tasks_with_positive_cf')
        if seen is not None:
            groups[name+'/actual_positive_cf_tasks']=[t for t in tasks if t in seen]
            groups[name+'/actual_cf_unseen_tasks']=[t for t in tasks if t not in seen]
    return groups


def e0(args):
    import e0_cohorts as cohorts
    import report_e0_support as support
    plan=read(HERE/'PLAN.json');tasks=plan['tasks50']
    cohorts.cohorts=hard_cohorts
    original_support=support.build_support
    def hard_support(scene_root,cf_root,plan=None):
        report=original_support(scene_root,cf_root,plan)
        report['groups']={'hard_dev8':report['groups']['intended_cf_train_tasks16']}
        report['environment_protocol']='robotwin2_demo_randomized_hard8_v1'
        report['is_original_dev8_not_new_task_unseen16']=True
        return report
    support.build_support=hard_support
    spec=importlib.util.spec_from_file_location('hard8_existing_e0_analysis',SCALE/'analyze_e0.py')
    analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
    analysis.HERE=HERE
    out=args.root/f'reports/e0_r{args.replicate}'
    sys.argv=[str(SCALE/'analyze_e0.py'),'--jobs',str(args.root/'paired/JOBS.json'),
        '--models',','.join(MODELS),'--replicate',str(args.replicate),
        '--cf-root',str(args.root/'cf_feasibility'),'--calibration-root',str(args.root/'calibration_view'),'--output',str(out)]
    analysis.main()
    from e0_v11 import exclusive_json
    exclusive_json(out/'HARD_PROTOCOL.json',dict(task_config='demo_randomized',tasks=tasks,
        original_dev8=True,cf_unseen16_claim=False,e0_step_instruction='Existing step captions and exact original step predicates',
        whole_task_instruction='Official unseen wording pool, selected from the frozen hard scene panel',
        calibration='B0 and CF experts use the same hard scenes; clean cache reuse forbidden',
        exposure='Historical positive-CF exposure metadata retained for each model/task'))


def e1(args):
    import e0_v11 as v11
    plan=read(HERE/'PLAN.json');tasks=plan['tasks50'];rows={m:{} for m in MODELS}
    sources=[];identities=set();technical=[]
    for entry in read(args.root/'paired/JOBS.json')['jobs']:
        job=read(entry['job'])
        if job['kind']!='e1' or job['case'] not in MODELS:continue
        identities.add((job['machine'],job['batch_id'],job['scene_manifest_sha256']))
        for task in job['tasks']:
            for ep in job['episodes']:
                path=Path(job['out'])/task/f'episode{ep:03d}'/'result.json'
                if not path.exists():continue
                r=read(path);sources.append(str(path))
                if not r.get('complete') or r.get('skipped'):
                    technical.append(dict(model=job['case'],path=str(path),complete=r.get('complete'),skipped=r.get('skipped')));continue
                rows[job['case']][(task,ep,r['seed'])]=r
    if len(identities)!=1:raise ValueError('Hard E1 requires one machine, batch and scene manifest')
    def paired(task=None):
        keys=sorted(set(rows[MODELS[0]])&set(rows[MODELS[1]]))
        if task is not None:keys=[k for k in keys if k[0]==task]
        value=v11.paired_stats(keys,[rows[m] for m in MODELS],lambda r:bool(r['success'])) if keys else None
        if value:
            for field in ('means','ci95','delta_vs_first','delta_ci95','wins_losses','sign_p'):
                value[field]=dict(zip(MODELS,value[field]))
        return value
    totals={m:dict(expected=len(tasks)*20,completed=len(rs),success=sum(bool(r['success']) for r in rs.values()),
        by_task={t:dict(expected=20,completed=sum(k[0]==t for k in rs),success=sum(bool(r['success']) for k,r in rs.items() if k[0]==t)) for t in tasks}) for m,rs in rows.items()}
    report=dict(task_config='demo_randomized',environment_protocol='robotwin2_demo_randomized_hard8_v1',
        models=MODELS,machine_batch_manifest=list(next(iter(identities))),original_dev8=True,cf_unseen16_claim=False,
        totals=totals,paired=paired(),by_task={t:paired(t) for t in tasks},technical_or_skipped=technical,sources=sources,
        missing_is_not_failure=True,comparison='Same hard scenes, instruction and physical machine; noise replicate 0')
    out=args.root/'reports/e1';out.mkdir(parents=True,exist_ok=True)
    v11.exclusive_json(out/'REPORT.json',report)
    lines=['# Hard dev8 E1','', 'demo_randomized; same-machine paired FM42 versus bottleneck42.', '',
           '| Task | FM42 success/completed | Bottleneck42 success/completed |','|---|---:|---:|']
    for task in tasks:
        a,b=[totals[m]['by_task'][task] for m in MODELS]
        lines.append(f'| {task} | {a["success"]}/{a["completed"]} | {b["success"]}/{b["completed"]} |')
    lines+=['', 'Missing/technical scenes are listed separately, not filled as zero.']
    with (out/'REPORT.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(out/'REPORT.json'),totals=totals,paired=report['paired'])))


def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['e0','e1']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--replicate',type=int,choices=[0,1],default=0);args=p.parse_args();args.root=args.root.resolve()
    return e0(args) if args.kind=='e0' else e1(args)


if __name__=='__main__':main()
