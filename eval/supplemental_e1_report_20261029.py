"""Finite CPU paired reports for the four authorized E1 supplements."""
import hashlib
import json
from pathlib import Path
import e0_v11 as e0

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'validation/supplemental_e1_20261029'
PAIRS={
 'baseline_s42_noise':('e1_explore20261027_motiona100_20261027_v2_push_s42','e1_supp20261029_push_s42_rep1'),
 'baseline_s43_noise':('e1_followup20261027_motiona100_20261027_v2_push_s43','e1_supp20261029_push_s43_rep1'),
 'fm_s42_exec10_vs25':('e1_explore20261027_motiona100_20261027_v2_push_s42','e1_supp20261029_push_s42_exec10'),
 'bridge_s42_exec10_vs25':('e1_explore20261027_explore_e1_bridge_s42','e1_supp20261029_bridge_s42_exec10'),
 'bridge_vs_fm_at_exec10':('e1_supp20261029_push_s42_exec10','e1_supp20261029_bridge_s42_exec10'),
}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    output=HERE/'PAIRED_REPORT.json'
    if output.exists():print(json.dumps(dict(status='EXISTING_REPORT',output=str(output))));return
    reports={};sources={};cache={}
    def load(name):
        if name in cache:return cache[name]
        root=ROOT/'eval/results'/name;summary=read(root/'summary.json')
        if not summary.get('complete') or summary.get('episodes')!=160:raise ValueError('WAIT_COMPLETE '+name)
        rows={}
        for p in root.glob('*/episode*/result.json'):
            row=read(p);key=(row['task'],row['episode']);assert key not in rows and row.get('complete')
            rows[key]=row;sources[str(p)]=sha(p)
        assert len(rows)==160
        for n in ['spec.json','summary.json']:
            p=root/n;sources[str(p)]=sha(p)
        cache[name]=rows;return rows
    for label,names in PAIRS.items():
        try:arms=[load(n) for n in names]
        except (ValueError,FileNotFoundError) as error:reports[label]=dict(status='WAIT_OR_FAILED_INPUT',error=str(error));continue
        keys=sorted(arms[0]);assert set(keys)==set(arms[1])
        for k in keys:
            assert all(arms[0][k].get(f)==arms[1][k].get(f) for f in ['task','episode','seed','language','step_limit'])
        stats=e0.paired_stats(keys,arms,lambda r:bool(r['success']))
        calls=[sum(len(a[k]['calls']) for k in keys) for a in arms]
        reports[label]=dict(status='COMPLETE',names=names,successes=[sum(a[k]['success'] for k in keys) for a in arms],
            paired=stats,by_task={t:[sum(a[k]['success'] for k in keys if k[0]==t) for a in arms] for t in sorted({k[0] for k in keys})},
            inference_calls=calls,call_multiplier_vs_first=calls[1]/calls[0],
            physical_commands=[sum(a[k]['steps'] for k in keys) for a in arms],
            protocol=[{f:next(iter(a.values())).get(f) for f in ['checkpoint','execute','replicate','variant','step_limit']} for a in arms])
    result=dict(status='COMPLETE' if all(r['status']=='COMPLETE' for r in reports.values()) else 'PARTIAL',reports=reports,
        source_sha256=sources,method_sha256=sha(Path(__file__)),
        caveats=['Noise repetitions are not independent training seeds.','Exec10 changes observation/inference frequency, not the physical action budget.','Scene-bootstrap confidence intervals are conditional on these checkpoints and fixed panels.'])
    temporary=output.with_suffix('.part');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.rename(output)
    print(json.dumps(dict(status=result['status'],output=str(output))))
if __name__=='__main__':main()
