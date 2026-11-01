"""CPU-only strict shard merge and model-level E0 association for NEW protocol.

No GPU imports. --merge requires every frozen row exactly once. --analyze joins
only model identities across private diagnostics and official E0, never states
or rows; it cannot estimate rowwise AUROC or predict an unseen model.
"""
from __future__ import annotations
import argparse
import collections
import json
import math
from pathlib import Path

import conditional_sensitivity_full_validation as core


def row_key(row):return (row['model'],row['pair_index'],row['draw'],row['time'],row['panel'],row['anchor'])
def expected_inventory(plan,models=None):
    return {(model,case['pair_index'],draw,t,panel,anchor)
        for model in (models or plan['model_order']) for case in plan['cases']
        for draw in range(plan['draws']) for t in plan['times'] for panel in plan['panels']
        for anchor in (plan['anchors'] if panel=='common_input' else [None])}


def verify_inventory(rows,plan,models=None):
    keys=[row_key(row) for row in rows];seen=set(keys);expected=expected_inventory(plan,models)
    if len(keys)!=len(seen):raise ValueError('Duplicate diagnostic rows are forbidden')
    if seen!=expected:raise ValueError(f'Incomplete/foreign inventory: missing={len(expected-seen)},unexpected={len(seen-expected)}')
    cases={case['pair_index']:case for case in plan['cases']}
    for row in rows:
        if any(row.get(k)!=v for k,v in cases[row['pair_index']].items()):raise ValueError('Row metadata differs from frozen case')
    return seen


def merge(shards,out):
    if out.exists():raise FileExistsError('Preserve previous merge')
    rows=[];plan=None;models=[];sources=[]
    for path in shards:
        report=json.loads((path/'report.json').read_text());execution=json.loads((path/'execution.json').read_text());selection=json.loads((path/'selection.json').read_text())
        if report.get('status')!='PASS_READONLY_SHARD' or report.get('optimizer_steps')!=0 or report.get('checkpoint_writes')!=0 or report.get('parameters_exactly_unchanged') is not True or report.get('checkpoint_files_stat_unchanged') is not True:raise ValueError('Shard is not completed read-only PASS')
        if report.get('summary_sha256')!=core.sha(path/'summary.json'):raise ValueError('Shard summary SHA differs')
        if execution['global_selection_sha256']!=core.sha(path/'selection.json'):raise ValueError('Execution selection SHA differs')
        if plan is not None and plan!=selection:raise ValueError('Shard selections differ; exact global freeze required')
        plan=selection
        if report['source_sha256']!=plan['source_sha256'] or plan['source_sha256']!=core.source_sha():raise ValueError('Frozen shard/source mismatch')
        if report['models_completed']!=execution['models'] or set(models)&set(execution['models']):raise ValueError('Missing/repeated model execution')
        shard_rows=[json.loads(line) for line in (path/'rows.jsonl').read_text().splitlines() if line]
        if report['rows_done']!=len(shard_rows) or execution['expected_rows']!=len(shard_rows):raise ValueError('Shard completion row count differs')
        verify_inventory(shard_rows,plan,execution['models']);models+=execution['models'];rows+=shard_rows
        hashes={name:core.sha(path/name) for name in ('report.json','execution.json','selection.json','rows.jsonl','summary.json')}
        hashes.update({name+'_predictions.npz':core.sha(path/(name+'_predictions.npz')) for name in execution['models']})
        sources.append(dict(path=str(path),models=execution['models'],sha256=hashes))
    if plan is None:raise ValueError('No shards supplied')
    verify_inventory(rows,plan)
    if set(models)!=set(plan['model_order']) or len(rows)!=plan['expected_rows']:raise ValueError('Incomplete global eight-model coverage')
    out.mkdir(parents=True);core.write_new(out/'selection.json',plan)
    rows.sort(key=lambda r:(plan['model_order'].index(r['model']),r['pair_index'],r['draw'],plan['times'].index(r['time']),r['panel'],-1 if r['anchor'] is None else r['anchor']))
    with (out/'rows.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    core.write_new(out/'summary.json',dict(protocol=core.PROTOCOL,groups=core.aggregate(rows),analysis_contract=plan['analysis_contract'],e0_status='WAIT_UNIFIED_E0'))
    core.write_new(out/'merge_manifest.json',dict(protocol=core.PROTOCOL,status='PASS_MERGED_GLOBAL_INVENTORY',created_utc=core.now(),models=plan['model_order'],rows=len(rows),expected_rows=plan['expected_rows'],source_shards=sources,selection_sha256=core.sha(out/'selection.json'),rows_sha256=core.sha(out/'rows.jsonl'),summary_sha256=core.sha(out/'summary.json'),optimizer_steps=0,checkpoint_writes=0,inference_only=True,e0_status='WAIT_UNIFIED_E0'))
    return dict(status='PASS_MERGED_GLOBAL_INVENTORY',out=str(out),rows=len(rows))


def average_ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);ranks=[0.]*len(values);start=0
    while start<len(order):
        end=start+1
        while end<len(order) and values[order[end]]==values[order[start]]:end+=1
        rank=.5*(start+1+end)
        for i in order[start:end]:ranks[i]=rank
        start=end
    return ranks


def pearson(x,y):
    if len(x)<3:return None
    mx=sum(x)/len(x);my=sum(y)/len(y);a=[v-mx for v in x];b=[v-my for v in y];den=math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    return sum(u*v for u,v in zip(a,b))/den if den>0 else None


def correlations(points):
    x=[p['diagnostic'] for p in points];y=[p['e0_rate'] for p in points]
    leave=[pearson(x[:i]+x[i+1:],y[:i]+y[i+1:]) for i in range(len(x))]
    leave=[v for v in leave if v is not None]
    return dict(n_models=len(points),models=[p['model'] for p in points],pearson=pearson(x,y),spearman=pearson(average_ranks(x),average_ranks(y)),leave_one_model_out_pearson_range=[min(leave),max(leave)] if leave else None,pvalues=None,inference='descriptive dependent model family; leave-one range is not a confidence interval',points=points)


def load_e0_records(table):
    if table.get('protocol')!='full_validation_conditional_e0_rows_v1':raise ValueError('Wrong E0 row-source table protocol')
    valid={};coverage={}
    for model,spec in core.MODEL_SPECS.items():
        record=table.get('models',{}).get(model,{})
        if record.get('status')!='COMPLETE' or record.get('verified_complete') is not True:
            coverage[model]=dict(status='MISSING_OR_UNVERIFIED_E0',platform=record.get('platform'));continue
        if record.get('checkpoint')!=spec['checkpoint']:raise ValueError('E0 checkpoint identity differs: '+model)
        for path_key,sha_key in (('raw_rows','raw_rows_sha256'),('complete_proof','complete_proof_sha256')):
            if not record.get(path_key) or core.sha(record[path_key])!=record.get(sha_key):raise ValueError('E0 source/proof SHA differs: '+model)
        rows={}
        for line in Path(record['raw_rows']).read_text().splitlines():
            row=json.loads(line);key=tuple(row['key'])
            if key in rows:raise ValueError('Duplicate official E0 key')
            rows[key]=row
        valid[model]=dict(record=record,rows=rows)
        coverage[model]=dict(status='VERIFIED_COMPLETE_SOURCE',platform=record['platform'],rows=len(rows),raw_rows_sha256=record['raw_rows_sha256'],complete_proof_sha256=record['complete_proof_sha256'])
    return valid,coverage


def e0_panels(records):
    if not records:return {}
    common=set.intersection(*(set(value['rows']) for value in records.values()));panels={kind:[] for kind in ('arm','object','motion')}
    for key in sorted(common):
        values={model:r['rows'][key] for model,r in records.items()};rows=list(values.values());condition=rows[0]['condition']
        if len({r['caption_signature'] for r in rows})!=1:raise ValueError('Official E0 caption/signature mismatch')
        if any(r['trivial'] or r.get('trace_empty') for r in rows):continue
        if condition=='arm' and all(r['expert']=='followed' and r['arm_follow'] is not None for r in rows):get=lambda r:r['arm_follow']
        elif condition=='object' and all(r['expert']=='followed' and r.get('endpoint',{}).get('nearer') is not None for r in rows):get=lambda r:r['endpoint']['nearer']
        elif condition=='motion' and all(r['motion_follow'] is not None for r in rows):get=lambda r:r['motion_follow']
        else:continue
        panels[condition].append((key,{model:bool(get(r)) for model,r in values.items()}))
    result={}
    for kind,items in panels.items():
        n=len(items);key_bytes=json.dumps([list(key) for key,_ in items],separators=(',',':')).encode()
        result[kind]=dict(n=n,key_sha256=__import__('hashlib').sha256(key_bytes).hexdigest(),models={model:dict(follow=sum(values[model] for _,values in items),n=n,rate=sum(values[model] for _,values in items)/n if n else None) for model in records})
    return result


def analyze(merged,e0_table,out,hardware_sensitivity=False):
    if out.exists():raise FileExistsError('Preserve prior association analysis')
    manifest=json.loads((merged/'merge_manifest.json').read_text());selection=json.loads((merged/'selection.json').read_text());summary=json.loads((merged/'summary.json').read_text())
    if manifest.get('status')!='PASS_MERGED_GLOBAL_INVENTORY' or manifest['selection_sha256']!=core.sha(merged/'selection.json') or manifest['summary_sha256']!=core.sha(merged/'summary.json') or manifest['rows_sha256']!=core.sha(merged/'rows.jsonl'):raise ValueError('Merged source SHA/status differs')
    records,coverage=load_e0_records(json.loads(e0_table.read_text()));uniform={m:r for m,r in records.items() if r['record']['platform']=='H20'}
    panels=e0_panels(uniform);results=[];contrasts=[]
    views=[('unified_H20',uniform,panels)]
    if hardware_sensitivity:views.append(('explicit_mixed_hardware_sensitivity',records,e0_panels(records)))
    for view_name,view_models,view_panels in views:
        for t in selection['times']:
            for kind in ('arm','object','motion'):
                for metric in ('direction_alignment_score','conditional_sensitivity_ratio','endpoint_correct_mse'):
                    points=[]
                    for group in summary['groups']:
                        model=group['model'];diag=group['metrics'][metric]['macro_task_scene_mean']
                        if model in view_models and group['kind']==kind and group['time']==t and group['panel']=='common_input' and diag is not None:
                            rate=view_panels[kind]['models'][model]['rate']
                            if rate is not None:points.append(dict(model=model,diagnostic=diag,e0_rate=rate,e0_n=view_panels[kind]['n'],family=core.MODEL_SPECS[model]['family']))
                    result=dict(view=view_name,time=t,kind=kind,diagnostic_metric=metric,primary=(t==.99 and metric=='direction_alignment_score' and view_name=='unified_H20'),**correlations(points));results.append(result)
                    by_model={p['model']:p for p in points}
                    for candidate,baseline in core.CONTRASTS:
                        if candidate in by_model and baseline in by_model:
                            a,b=by_model[candidate],by_model[baseline];contrasts.append(dict(view=view_name,time=t,kind=kind,metric=metric,candidate=candidate,baseline=baseline,diagnostic_delta=a['diagnostic']-b['diagnostic'],e0_delta=a['e0_rate']-b['e0_rate'],inference='named descriptive within-family/recipe contrast, no significance claim'))
    status='DESCRIPTIVE_UNIFIED_EIGHT_AVAILABLE' if len(uniform)==8 else 'WAIT_UNIFIED_E0'
    out.mkdir(parents=True);core.write_new(out/'model_association.json',dict(protocol=core.PROTOCOL,status=status,created_utc=core.now(),analysis_contract=selection['analysis_contract'],e0_coverage=coverage,unified_model_n=len(uniform),official_e0_panels=panels,correlations=results,named_contrasts=contrasts,rowwise_join_performed=False,rowwise_auroc_computed=False,unknown_model_prediction_validated=False,merged_manifest_sha256=core.sha(merged/'merge_manifest.json'),e0_table_sha256=core.sha(e0_table),source_sha256=core.source_sha()))
    return dict(status=status,out=str(out),unified_models=len(uniform))


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--merge',type=Path,nargs='+');mode.add_argument('--analyze',type=Path)
    parser.add_argument('--e0-table',type=Path);parser.add_argument('--hardware-sensitivity',action='store_true');parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out=args.out.resolve()
    if not args.out.is_relative_to(core.ROOT/'validation/loss_common_input_20261026'):raise ValueError('Keep new diagnostic analysis in validation root')
    if args.merge:result=merge([p.resolve() for p in args.merge],args.out)
    else:
        if args.e0_table is None:raise ValueError('--analyze requires verified --e0-table')
        result=analyze(args.analyze.resolve(),args.e0_table.resolve(),args.out,args.hardware_sensitivity)
    print(json.dumps(result))


if __name__=='__main__':main()
