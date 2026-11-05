"""Read-only partial A100 snapshot; frozen judges, paired completed scenes."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

E = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(E/'eval'))
sys.path.insert(0, str(E/'monitoring/task_running_20261105'))
import e0_v11 as e0
import six_panel_report_20261027_r2 as six
import probe

PROVENANCE = {}
def read(path):
    p = Path(path)
    b = p.read_bytes()
    PROVENANCE[str(p)] = hashlib.sha256(b).hexdigest()
    return json.loads(b)

def whole(names):
    roots = [E/'eval/results'/n for n in names]
    maps = [{(r['task'], r['episode']): r for p in root.glob('*/episode*/result.json')
             if (r := read(p)).get('complete') is True} for root in roots]
    keys = sorted(set.intersection(*(set(x) for x in maps)))
    mismatch = [(k, field) for k in keys for field in ('seed','language','execute','arm','variant','replicate')
                if any(x[k].get(field) != maps[0][k].get(field) for x in maps[1:])]
    assert not mismatch, mismatch[:5]
    specs = [read(p/'spec.json') for p in roots]
    launches = []
    for p in roots:
        fs = sorted(p.glob('BATCH_LAUNCH*.json'))
        launches.append(read(fs[-1]) if fs else {})
    stats = six.named_stats(e0.paired_stats(keys,maps,lambda r:bool(r['success'])), names)
    return dict(status='PARTIAL', names=names, common_n=len(keys), stats=stats,
                own_progress={n:dict(completed=len(m),successes=sum(bool(r['success']) for r in m.values()),
                                    summary=read(root/'summary.json')) for n,m,root in zip(names,maps,roots)},
                protocol_mismatches=mismatch, specs=specs, launches=launches,
                by_task={t:six.named_stats(e0.paired_stats([k for k in keys if k[0]==t],maps,lambda r:bool(r['success'])),names)
                         for t in sorted({k[0] for k in keys})})

def steps(names):
    thresholds = read(e0.OUT/'b0_grasp_p90.json')
    expert = e0.expert_outcomes([e0.EXPERT_RUN])
    p90 = {k:v['p90'] for k,v in thresholds['tasks'].items()}
    loaded = [e0.load(n,expert,p90) for n in names]
    arms = [x[0] for x in loaded]
    detail = e0.build_report(names,arms,[x[1] for x in loaded],thresholds,False)
    assert not detail['paired_caption_or_frames_mismatches']
    common = sorted(set.intersection(*(set(a) for a in arms)))
    kept = [k for k in common if not any(a[k]['trivial'] for a in arms)]
    panels = {label:six.named_stats(detail['cells'].get(cell),names) for label,cell in six.FIELDS.items()}
    rem = [k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push']
    panels['remaining_motion'] = six.named_stats(e0.paired_stats(rem,arms,lambda r:r['motion_follow']),names)
    panels['all_motion'] = six.named_stats(detail['cells'].get('motion/judged_follow'),names)
    return dict(status='PARTIAL', names=names, panels=panels,
                own_progress={n:read(E/'eval/results'/n/'summary.json') for n in names},
                common_scenes=len({k[:2] for k in common}), paired=detail['paired'], kept=detail['kept'],
                excluded_trivial=detail['excluded_trivial'], diagnostics=detail['diagnostics'],
                motion_by_pair={cell.split('/')[1]:six.named_stats(value,names) for cell,value in detail['cells'].items()
                                if cell.startswith('motion/') and cell.endswith('/judged_follow') and len(cell.split('/'))==3})


result=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),machine='deepx-a100-40g-3',
            e1_cfg=whole(['a100r2_20261030_e1_fm42_screen2','a100r2add_20261031_e1_fm42cfg15_screen2']),
            e1_e4=whole(['ainterp_20261031_e1_fm42_r0','ainterp_20261031_e1_i1e4w01_r0']),
            e0_e4=steps(['ainterp_20261031_e0_fm42_r0','ainterp_20261031_e0_i1e4w01_r0']),
            e0_press=steps(['ainterp_20261031_e0_fm43_r0','ainterp_20261031_e0_i2press43_r0']))
for key in ('e1_cfg','e1_e4','e0_e4','e0_press'):
    value=result[key]
    summaries=[v.get('summary',v) for v in value['own_progress'].values()]
    value['status']='COMPLETE' if all(v.get('complete') is True and v.get('episodes')==v.get('expected')==160 for v in summaries) else 'PARTIAL'
    value['source_runs']=[str(E/'eval/results'/n) for n in value['names']]
    for n in value['names']:
        root=E/'eval/results'/n
        for p in [root/'spec.json',root/'summary.json',*root.glob('*/episode*/result.json')]:
            if p.exists():read(p)
# Historical complete E0s are read as frozen evidence, not new remote status.
result['historical_complete_e0']={}
for label,rel in [('bottleneck_s43_confirmation','validation/live_status_20261105_0148/S43_E0_NOW.json'),('aux9000_old_craftdev','validation/live_review_20261105_0442/AUX9000_BOTH.json')]:
    d=read(E/rel)
    result['historical_complete_e0'][label]=dict(source=str(E/rel),source_utc=d['utc'],machine=d['machine'],batch=d.get('batch'),
        status=d['e0']['status'],combined=d['e0']['combined'],motion_by_pair=d['e0']['combined_motion_pairs'],note='Completed historical E0 evidence; its cached E1 is intentionally not used as current.')
result['source_sha256']=PROVENANCE
result['protocol_note']='A100 E0 uses frozen E0 v1.1 predicates and same-start pairing. CFG E1 screen2 uses episodes20..39; E4 and press endpoints use original episodes0..19. Mainline historical H20 panels remain separate. Technical/missing scenes are not zero-filled.'
target=Path(__file__).with_name('RESULTS_A100.json')
with target.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(str(target))
for key in ['e1_cfg','e1_e4']:
    s=result[key]['stats'];print(key,result[key]['status'],s['n'],s['successes'],s['delta_vs_first'],s['wins_losses'])
for key in ['e0_e4','e0_press']:
    print(key,result[key]['status'])
    for panel,s in result[key]['panels'].items():print(panel,s['n'],s.get('successes'),s.get('delta_vs_first'))
    for pair,s in result[key]['motion_by_pair'].items():print(pair,s['n'],s.get('successes'))
