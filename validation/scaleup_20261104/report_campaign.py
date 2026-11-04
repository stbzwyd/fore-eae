"""Append-only final/partial report for the expanded matched campaign."""
import collections,datetime,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(E/'eval'))
import e0_v11

def read(p):return json.loads(Path(p).read_text())
def main():
    models=['expanded_fm','expanded_bottleneck'];rows={m:{} for m in models};sources=[]
    for entry in read(HERE/'paired/JOBS.json')['jobs']:
        job=read(entry['job'])
        if job['kind']!='e1':continue
        for p in Path(job['out']).glob('*/episode*/result.json'):
            r=read(p);sources.append(str(p))
            if r.get('complete'):rows[job['case']][(r['task'],r['episode'],r['seed'])]=r
    totals={m:dict(completed=len(rs),expected=1000,success=sum(bool(r['success']) for r in rs.values()),by_task={t:dict(n=sum(k[0]==t for k in rs),success=sum(bool(r['success']) for k,r in rs.items() if k[0]==t)) for t in sorted({k[0] for k in rs})}) for m,rs in rows.items()}
    common=sorted(set(rows[models[0]])&set(rows[models[1]]))
    paired=e0_v11.paired_stats(common,[rows[m] for m in models],lambda r:bool(r['success'])) if common else None
    variants=collections.defaultdict(list)
    for p in (HERE/'variants').glob('*/validation/craft_variant_r4_20261101/*/*/episode*/*/result.json'):
        r=read(p);variants[r['model']].append(r);sources.append(str(p))
    expert={(r['task'],r['episode'],r['variant']):r for r in variants.get('expert',[])}
    def count(rs):return dict(n=len(rs),complete=sum(bool(r.get('complete')) for r in rs),task_complete=sum(r.get('verdict',{}).get('original_goal_success') is True for r in rs),specified_hand=sum(r.get('verdict',{}).get('requested_arm_key_actions') is True for r in rs),joint=sum(r.get('verdict',{}).get('constrained_success') is True for r in rs),unknown=sum(bool(r.get('complete')) and r.get('verdict',{}).get('constrained_success') is None for r in rs))
    vr={}
    for m,rs in variants.items():
        vr[m]={}
        for t in sorted({r['task'] for r in rs}):
            for v in ['standard','swap']:
                group=[r for r in rs if r['task']==t and r['variant']==v]
                feasible=[r for r in group if expert.get((t,r['episode'],v),{}).get('verdict',{}).get('constrained_success') is True]
                vr[m][t+'/'+v]=dict(all_fixed=count(group),expert_feasible=count(feasible))
    report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),machine='a100-3',batch='scaleup_20261104_fresh_v1',e1=totals,paired_e1=paired,paired_common=len(common),variants=vr,e0_reports=[str(HERE/f'reports/e0_r{r}/REPORT.json') for r in [0,1]],sources=sources)
    dest=HERE/'reports/WHOLE_TASK.json';dest.parent.mkdir(exist_ok=True)
    if dest.exists():raise FileExistsError('Existing report retained: '+str(dest))
    dest.write_text(json.dumps(report,indent=2)+'\n')
    # Publish the finite campaign result through the existing append-only ledger.
    import subprocess
    entry=dict(evaluation_id='scaleup_20261104_final',name='Expanded matched FM vs 32+32 bottleneck',status='COMPLETE' if all(v['completed']==1000 for v in totals.values()) else 'PARTIAL',eval_machine='a100-3',eval_batch='scaleup_20261104_fresh_v1',sources=[str(dest),*report['e0_reports']],results=dict(e1=totals,paired_e1=paired,variants=vr))
    p=HERE/'reports/LEDGER_ENTRY.json';p.write_text(json.dumps(entry,indent=2)+'\n')
    subprocess.run([sys.executable,str(E/'eval/results_ledger_20261030.py'),'append','--input',str(p)],check=True)
    print(json.dumps({'report':str(dest),'e1':totals,'paired_common':len(common)}))
if __name__=='__main__':main()
