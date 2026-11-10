"""CPU-only snapshot of existing core E1: calls, paired coverage, trace limits.

Never imports model/simulator code or writes source results. Only completed
episode results are read; an unfinished model is explicitly partial.
"""
from __future__ import annotations
import collections
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
TASKS = ['beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell',
         'handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad']
MODELS = {
 'plain4': ('coverage_20261109', 'curve4_20261109_plain_s42__core160_r0',
            'coverage_20261109/results/curve4_20261109_plain_s42/curve4_20261109_plain_s42__core160_r0'),
 'plain8': ('p_continue_20261107', 'pnext_20261107_9000_e1_r0',
            'p_continue_20261107/results/core/pnext_20261107_9000_e1_r0'),
 'plain16': ('p_continue_20261107', 'expandedplain_20261109_core_e1_r0',
             'p_continue_20261107/results/expanded_plain_core/expandedplain_20261109_core_e1_r0'),
 'bn8': ('bn42_continue_20261106/eval_runtime', 'bnext_20261106_9000_e1_r0',
         'bn42_continue_20261106/eval_runtime/results/bnext_20261106_9000_e1_r0'),
 'bn16': ('p_continue_20261107', 'expandedbn_20261108_core_e1_r0',
          'p_continue_20261107/results/expanded_core/expandedbn_20261108_core_e1_r0'),
 'bn4': ('coverage_20261109', 'curve4_20261109_bn_s42__core160_r0',
         'coverage_20261109/results/curve4_20261109_bn_s42/curve4_20261109_bn_s42__core160_r0'),
}

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')

def quartiles(xs):
    if not xs: return {'n': 0, 'q1': None, 'median': None, 'q3': None, 'iqr': None}
    q1,med,q3 = map(float,np.quantile(xs,[.25,.5,.75],method='linear'))
    return dict(n=len(xs),q1=q1,median=med,q3=q3,iqr=q3-q1,min=min(xs),max=max(xs))

def paired(a,b,hosts,seed=20261110):
    # delta = second model minus first; equal-size within-task paired resampling.
    keys=sorted(set(a)&set(b)); dif=np.array([int(b[k]['success'])-int(a[k]['success']) for k in keys])
    wins=int((dif>0).sum()); losses=int((dif<0).sum()); n=wins+losses
    sign=min(1.0, 2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.0
    rng=np.random.default_rng(seed); draws=np.zeros(20000)
    for task in TASKS:
        vals=np.array([int(b[k]['success'])-int(a[k]['success']) for k in keys if k[0]==task])
        if len(vals): draws += vals[rng.integers(0,len(vals),size=(len(draws),len(vals)))].sum(axis=1)
    ci=np.quantile(draws/len(keys),[.025,.975])
    checks={field: all(a[k].get(field)==b[k].get(field) for k in keys)
            for field in ['seed','language','replicate','execute','arm','variant','step_limit','rate','candidates','select']}
    return dict(n=len(keys),first_success=sum(a[k]['success'] for k in keys),second_success=sum(b[k]['success'] for k in keys),
                second_wins=wins,second_losses=losses,delta_pp=float(dif.mean()*100),
                bootstrap95_pp=(ci*100).tolist(),sign_two_sided_p=sign,
                scene_and_protocol_fields_equal=checks,same_host=hosts[0]==hosts[1],hosts=hosts,
                status='scene_paired_same_host' if hosts[0]==hosts[1] else 'EXPLORATORY_DIFFERENT_A100_HOSTS_NOT_SAME_MACHINE_CONFIRMATION',
                bootstrap='20000 paired episode resamples within each task; fixed task weights; RNG20261110; percentile CI',
                limitations='One training seed. CI conditions on these tasks/scenes, and does not include training-seed or between-host uncertainty.')

def main():
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(); rows={}; modelmeta={}; source=[]
    for name,(group,job,rel) in MODELS.items():
        root=E/'validation'/rel; spec=read(root/'spec.json')
        starts=sorted((E/'validation'/group/'jobs'/job).glob('attempt*/STARTED.json'))
        start=read(starts[-1]); records={}
        for p in sorted(root.glob('*/episode*/result.json')):
            d=read(p)
            if not d.get('complete') or d.get('task') not in TASKS: continue
            key=(d['task'],d['episode'],d['seed'],d.get('replicate',0))
            assert key not in records, (name,key)
            r={k:d.get(k) for k in ['task','episode','seed','language','success','steps','step_limit','checkpoint','replicate','execute','arm','variant','rate','candidates','select']}
            r.update(calls=len(d['calls']),source=str(p),sha256=sha(p),complete=True)
            records[key]=r;source.append(dict(model=name,**r))
        rows[name]=records
        modelmeta[name]=dict(name=job,root=str(root),host=start['host'],launch_receipt=str(starts[-1]),launch_sha256=sha(starts[-1]),
                             spec=spec,spec_sha256=sha(root/'spec.json'),completed=len(records),expected=160,
                             successes=sum(r['success'] for r in records.values()),complete=len(records)==160)
    write('EPISODE_SNAPSHOT.json',dict(utc=utc,records=source))
    write('SOURCE_CONTRACTS.json',dict(utc=utc,models=modelmeta,
        noise_contract=dict(source=str(E/'eval/eae_run.py'),source_sha256=sha(E/'eval/eae_run.py'),
                            implementation='SeedSequence([42,scene_seed,episode,call] + [replicate] iff replicate!=0), float32 normal (50,32)',
                            verification='eae_run.py lines44-47/153-158; every returned noise SHA asserted against request. Individual noise hashes not persisted in result.json.'),
        scene_panel_sha256={p.name:sha(p) for p in (E/'eval/scene_manifest_20261029_100pt/panels').glob('*.json')}))
    calls={}
    for name,rr in rows.items():
        calls[name]={}
        for task in TASKS:
            allrows=[r for r in rr.values() if r['task']==task]; success=[r for r in allrows if r['success']]
            calls[name][task]=dict(completed=len(allrows),expected=20,successes=len(success),
                                   success_calls=quartiles([r['calls'] for r in success]),
                                   success_steps=quartiles([r['steps'] for r in success]))
    write('SUCCESS_CALLS.json',dict(utc=utc,models=calls,
        interpretation='Success-only distributions; successful scene subsets differ across models. Lower calls alone does not prove decisiveness or faster motion. Every call replans a 50-frame chunk and executes up to25 commands.'))
    pairs={}
    for a,b in itertools.combinations(['plain4','plain8','plain16'],2):
        pairs[a+'__'+b]=paired(rows[a],rows[b],[modelmeta[a]['host'],modelmeta[b]['host']])
    write('PLAIN_COVERAGE_PAIRED.json',dict(utc=utc,comparisons=pairs))
    failure={}; failure_rows=[]
    for name,rr in rows.items():
        failure[name]={}
        for task in ['beat_block_hammer','click_alarmclock','click_bell']:
            rtask=[r for r in rr.values() if r['task']==task]; failed=[r for r in rtask if not r['success']]
            budget=sum(r['steps']>=r['step_limit'] for r in failed)
            failure[name][task]=dict(completed=len(rtask),successes=len(rtask)-len(failed),failures=len(failed),
                exhausted_command_budget=budget,not_exhausted_command_budget=len(failed)-budget,
                hover_raise_or_no_contact=None,wrong_object=None,wrong_hand=None,physical_cause_unknown=len(failed))
            failure_rows.extend(dict(model=name,**r,observable_end='command_budget_exhausted' if r['steps']>=r['step_limit'] else 'stopped_before_budget',physical_cause='UNKNOWN') for r in failed)
    write('FAILURE_OBSERVABLES.json',dict(utc=utc,models=failure,episodes=failure_rows,
        limitation='trajectory.npz stores14D command; physical_trajectory.npz stores joint positions/velocities/drive targets, no object/EE pose/contact. Timeout is terminal condition, not disjoint causal explanation. No simulator replay or inferred physical classification was performed.'))
    blank=read(E/'eval/blind_prompt_20261105/MANIFEST.json'); bs={ (s['task'],s['episode'],s['seed']):s['language'] for s in blank['scenes']}
    captions={}
    packs={'plain4':E/'training/coverage_20261109/packs/curve4/segments.json',
           'small8':E/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z/segments.json',
           'expanded16':E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1/segments.json'}
    for name,p in packs.items():
        rr=[r for r in read(p) if r.get('task')=='click_bell']
        captions[name]=dict(path=str(p),sha256=sha(p),bell_segments=len(rr),
                           by_kind=dict(collections.Counter(r['kind'] for r in rr)),
                           captions=dict(collections.Counter(r['caption'] for r in rr)))
    bell_lang=[dict(episode=r['episode'],seed=r['seed'],core=r['language'],blank_manifest_original=bs.get(('click_bell',r['episode'],r['seed'])),
                    equal=bs.get(('click_bell',r['episode'],r['seed']))==r['language']) for r in rows['plain8'].values() if r['task']=='click_bell']
    write('BELL_LANGUAGE.json',dict(utc=utc,core_vs_blank=bell_lang,cf_training=captions,
          conclusion='core and blank ORIGINAL instructions identical on their10 overlapping scenes. CF captions are step instructions, so differ in scope from full-task commands; this by itself is not a mismatch bug or proof of interference. Standard50-task training text not exhaustively audited here.'))
    md=['# Existing-result CPU analysis, 2026-11-10','',f'Snapshot UTC: {utc}. No training, simulation or inference was launched.','',
        '## Plain coverage comparison','',
        'All three have160 common scene/seed/episode keys and matching language,rep0,execute25,and official noise contract. Plain4 ran on A100-1; plain8/16 on A100-2. Therefore comparisons involving plain4 are exploratory across A100 nodes, not the requested same-machine confirmation.','',
        '| First → second | Success | Δ pp | Paired95% CI pp | Wins/losses | Exact sign p |','|---|---:|---:|---:|---:|---:|']
    for name,r in pairs.items():
        md.append(f"| {name.replace('__',' → ')} | {r['first_success']}→{r['second_success']}/160 | {r['delta_pp']:+.2f} | [{r['bootstrap95_pp'][0]:+.2f}, {r['bootstrap95_pp'][1]:+.2f}] | {r['second_wins']}/{r['second_losses']} | {r['sign_two_sided_p']:.4f} |")
    md+=['','The three point estimates do not establish a monotonic decrease or a causal data-volume effect: task coverage also changes. CIs describe scene sampling only; they do not incorporate hardware or training-seed variation.','',
         '## Successful-scene calls','',
         'Each cell is successful n; median [Q1,Q3]. Only complete160-models are in this table. bn4 is recorded separately as partial until all160 complete. Success subsets differ, so this is descriptive efficiency, not a matched-scene speed claim.','']
    complete=[n for n in MODELS if modelmeta[n]['complete']]
    md+=['| Task | '+' | '.join(complete)+' |','|---|'+'---|'*len(complete)]
    for task in TASKS:
        cells=[]
        for n in complete:
            r=calls[n][task]['success_calls'];cells.append(f"{r['n']}; {r['median']:g} [{r['q1']:g},{r['q3']:g}]" if r['n'] else '0; —')
        md.append('| '+task+' | '+' | '.join(cells)+' |')
    md+=['','Partial models: '+', '.join(f"{n} {m['completed']}/160" for n,m in modelmeta.items() if not m['complete'])+'.','',
         '## Bell and pressing-task failures','',
         '| Model | Hammer success/failure | Clock success/failure | Bell success/failure | Failures reaching budget, all3 |','|---|---:|---:|---:|---:|']
    for n in MODELS:
        vals=[failure[n][t] for t in ['beat_block_hammer','click_alarmclock','click_bell']]
        md.append('| '+n+' | '+' | '.join(f"{r['successes']}/{r['failures']}" for r in vals)+f" | {sum(r['exhausted_command_budget'] for r in vals)}/{sum(r['failures'] for r in vals)} |")
    md+=['','All physical failure causes remain UNKNOWN. Joint-only traces cannot establish hover/raise, wrong object, wrong hand, or contact. Exhausting the command budget can coexist with any of those causes and must not be called their alternative.','',
         'Core and blank-original bell wording matches exactly on the10 common scenes. Training CF captions are per-step hover/press/raise commands, unlike full-task instructions. Bell CF segment counts/kinds:']
    for n,r in captions.items():md.append(f"- {n}: {r['bell_segments']} segments, {r['by_kind']}.")
    md+=['','This metadata does not establish press↔raise counterfactual contamination: bell has no positive motion-CF segment in these packs. Correct hover/press/raise expert steps are not themselves wrong-action demonstrations. Whether cross-task data causes interference remains unproven.','',
         'Artifacts: SOURCE_CONTRACTS.json, EPISODE_SNAPSHOT.json, SUCCESS_CALLS.json, PLAIN_COVERAGE_PAIRED.json, FAILURE_OBSERVABLES.json, BELL_LANGUAGE.json.']
    (HERE/'REPORT.md').write_text('\n'.join(md)+'\n')
    write('CPU_CHECK.json',dict(utc=utc,checks={
        'plain_common160':all(x['n']==160 for x in pairs.values()),
        'scene_language_protocol_equal':all(all(x['scene_and_protocol_fields_equal'].values()) for x in pairs.values()),
        'quartiles_fixture':quartiles([1,2,3,4])['median']==2.5,
        'partial_not_called_complete':all(m['complete']==(m['completed']==160) for m in modelmeta.values()),
        'unknown_physical_causes_preserved':all(r['physical_cause']=='UNKNOWN' for r in failure_rows)}))
    print(json.dumps(dict(utc=utc,models={n:{k:v for k,v in m.items() if k in ['host','completed','successes']} for n,m in modelmeta.items()},paired=pairs),indent=2))

if __name__=='__main__':main()
