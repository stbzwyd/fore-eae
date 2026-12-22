"""Additive FM probe with parallel real14/full32 errors and post-hoc step-boundary strata.

GPU (when separately scheduled): JAX fm_probe_stratified.py run --checkpoint CKPT --variant check --out NEW.json
CPU only: SIM fm_probe_stratified.py report --input b0=OLD.json v2=OLD.json --out NEW.json
Legacy scalar rows only support measured 32-dim cells; 14-dim cells remain NOT_MEASURED.
No registered output or gate is overwritten. All stratification is explicitly post-hoc.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
KINDS=('arm','object','motion','other_step')
WINDOWS=('all','remaining_ge50','remaining_lt50')
PROTOCOL='FM parallel14/full32 posthoc v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,value,overwrite=False):
    path=Path(path)
    if path.exists() and not overwrite:raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.partial')
    with tmp.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if path.exists() and not overwrite:raise FileExistsError(path)
    tmp.replace(path)

def remaining_rows(rows,data):
    cache={};out=[];sources={}
    for original in rows:
        row=dict(original);key=row['task'],row['episode']
        if key not in cache:
            path=data/key[0]/f'episode{key[1]:03d}.json'
            cache[key]=json.loads(path.read_text());sources[str(path)]=sha(path)
        meta=cache[key];step=meta['steps'][row['step']]
        remaining=int(step['end'])-int(row['frame'])
        if remaining<=0 or row['prompt']!=step['caption']:raise ValueError('row is outside its source step or caption differs')
        if 'remaining_frames' in row and row['remaining_frames']!=remaining:raise ValueError('remaining-frame provenance differs')
        row['remaining_frames']=remaining;out.append(row)
    return out,sources

def key(row):return row['task'],row['episode'],row['frame'],row['step']
def errors(row,dims):
    value=(row.get('errors_by_dims') or {}).get(str(dims))
    if value is not None:return value
    if dims==32 and 'e_true' in row:
        return dict(step=row['e_true'],**{kind:row.get('e_cf_'+kind) for kind in KINDS})
    return None

def finite(value):return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)

def summarize_cell(rows,dims):
    import numpy as np
    by_kind=collections.defaultdict(lambda:collections.defaultdict(list))
    measured=0
    for row in rows:
        value=errors(row,dims)
        if value is None:continue
        if not finite(value.get('step')) or value['step']<0:raise ValueError('invalid measured true error')
        measured+=1
        for kind in KINDS:
            if value.get(kind) is None:continue
            if not finite(value[kind]) or value[kind]<0:raise ValueError('invalid measured counterfactual error')
            ratio=math.log(max(value[kind],1e-12))-math.log(max(value['step'],1e-12))
            by_kind[kind][row['task'],row['episode']].append(ratio)
    result=dict(status='COMPLETE' if measured==len(rows) and measured else 'PARTIAL' if measured else 'NOT_MEASURED',
                input_samples=len(rows),samples=measured,scenes=len({(r['task'],r['episode']) for r in rows if errors(r,dims) is not None}))
    for kind in KINDS:
        groups=by_kind[kind]
        if not groups:
            result[kind]=dict(n=0,scenes=0,acc=None,median_logratio=None,ratio2=None,ci95=None);continue
        values=list(map(np.asarray,groups.values()));joined=np.concatenate(values);rng=np.random.default_rng(0)
        draws=np.empty((2000,3))
        for i in range(2000):
            sample=np.concatenate([values[j] for j in rng.integers(len(values),size=len(values))])
            draws[i]=[np.mean(sample>0),np.median(sample),np.mean(sample>np.log(2))]
        result[kind]=dict(n=len(joined),scenes=len(groups),acc=float(np.mean(joined>0)),median_logratio=float(np.median(joined)),ratio2=float(np.mean(joined>np.log(2))),ci95={name:np.quantile(draws[:,i],[.025,.975]).tolist() for i,name in enumerate(('acc','median_logratio','ratio2'))})
    return result

def stratified(rows):
    subsets={'all':rows,'remaining_ge50':[r for r in rows if r['remaining_frames']>=50],
             'remaining_lt50':[r for r in rows if r['remaining_frames']<50]}
    return {f'{dims}/{window}':summarize_cell(selected,dims) for dims in (14,32) for window,selected in subsets.items()}

def summary_metadata():
    return dict(protocol=PROTOCOL,posthoc=True,registered_gate_modified=False,
        strata_definition='remaining_frames = source step.end - frame; remaining_ge50 iff >=50; remaining_lt50 iff <50',
        dimension_definition='14 = first 14 real robot action coordinates; 32 = all coordinates including 18 padding',
        statistics=dict(bootstrap_unit=['task','episode'],bootstrap_samples=2000,bootstrap_seed=0),
        error_definition='mean((v_t-u_t)^2); not normalized action log likelihood',
        caveats=['Remaining-frame strata were defined after viewing the original probe results.',
                 'Missing 14-dim errors cannot be recovered from legacy 32-dim scalar means.',
                 'A stratified result does not replace the originally registered unstratified 32-dim gate.'])

def markdown(report):
    lines=['# Parallel FM probe report (post-hoc strata)','',
           '14 real action dimensions and 32 full dimensions are reported separately. Original registered outputs/gate remain unchanged.',
           'Missing measurements are n/a. CIs resample scenes (2,000 draws, seed 0).','',
           '| model | dimensions | remaining frames | kind | N | accuracy [95% CI] | median log-ratio | ratio >2 |',
           '|---|---:|---|---|---:|---:|---:|---:|']
    models=report.get('models',{'checkpoint':report})
    for model,value in models.items():
        for cell,stats in value['stratified'].items():
            dims,window=cell.split('/')
            for kind in KINDS:
                metric=stats[kind];ci=metric['ci95']
                acc='n/a' if metric['acc'] is None else f"{metric['acc']:.4f} [{ci['acc'][0]:.4f}, {ci['acc'][1]:.4f}]"
                median='n/a' if metric['median_logratio'] is None else f"{metric['median_logratio']:.5f}"
                ratio='n/a' if metric['ratio2'] is None else f"{metric['ratio2']:.4f}"
                lines.append(f"| {model} | {dims} | {window} | {kind} | {metric['n']} | {acc} | {median} | {ratio} |")
    return '\n'.join(lines)+'\n'

def plot_report(report,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    directory=Path(directory)
    if directory.exists():raise FileExistsError(directory)
    directory.mkdir(parents=True)
    models=report['models'];cells=['14/remaining_ge50','14/remaining_lt50','32/remaining_ge50','32/remaining_lt50']
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,kind in zip(axes.flat,KINDS):
        missing=set()
        for offset,(name,value) in enumerate(models.items()):
            x=[];y=[];low=[];high=[]
            for i,cell in enumerate(cells):
                metric=value['stratified'][cell][kind]
                if metric['acc'] is None:missing.add(i);continue
                x.append(i+(offset-(len(models)-1)/2)*.06);y.append(metric['acc'])
                ci=metric['ci95']['acc'];low.append(max(0,metric['acc']-ci[0]));high.append(max(0,ci[1]-metric['acc']))
            if x:ax.errorbar(x,y,yerr=[low,high],marker='o',capsize=3,label=name,linewidth=1)
        for i in missing:
            if not any(value['stratified'][cells[i]][kind]['acc'] is not None for value in models.values()):
                ax.text(i,.5,'n/a',ha='center',color='gray')
        ax.set_title(kind);ax.set_xticks(range(4),['14: ≥50','14: <50','32: ≥50','32: <50'])
        ax.set_ylim(-.03,1.03);ax.set_ylabel('P(counterfactual error > true error)');ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig.suptitle(('SYNTHETIC TEST ONLY — ' if report.get('synthetic') else '')+'Post-hoc dimensions × remaining-step strata\nScene-bootstrap 95% CI; original registered 32/all gate unchanged')
    for suffix in ('png','pdf','svg'):fig.savefig(directory/f'comparison.{suffix}',dpi=160)
    plt.close(fig)
    return {p.name:sha(p) for p in sorted(directory.iterdir())}


def dual_flow_errors(self,observation,actions,noise,time):
    """One physical network forward, using the production _mean_flow_error for both reductions."""
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask,_mean_flow_error
    observation=_model.preprocess_observation(None,observation,train=False)
    t=time[:,None,None];x_t=t*noise+(1-t)*actions;u_t=noise-actions
    prefix,pm,pa=self.embed_prefix(observation)
    suffix,sm,sa,cond=self.embed_suffix(observation,x_t,time)
    mask=jnp.concatenate([pm,sm],axis=1);ar=jnp.concatenate([pa,sa],axis=0)
    (_,output),_=self.PaliGemma.llm([prefix,suffix],mask=make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1,adarms_cond=[None,cond])
    prediction=self.action_out_proj(output[:,-self.action_horizon:])
    return jnp.stack([_mean_flow_error(prediction,u_t,14),_mean_flow_error(prediction,u_t,None)],axis=-1)

def run_probe(args):
    for path in (args.out,args.out.with_suffix('.rows.jsonl'),args.out.with_suffix('.md')):
        if path.exists():raise FileExistsError(path)
    sys.path.insert(0,str(RUN/'training'))
    import eae_config
    eae_config.prepare_imports()
    import jax
    import jax.numpy as jnp
    import numpy as np
    import eae_serve
    from ck_heldout_eval import samples
    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils
    _,cfg=eae_config.build_config(variant=args.variant,exp_name='fm_probe_stratified')
    policy=policy_config.create_trained_policy(cfg,args.checkpoint,sample_kwargs={'num_steps':10})
    evaluate=nnx_utils.module_jit(types.MethodType(dual_flow_errors,policy._model))
    files=sorted(p for p in args.data.glob('*/episode*.json') if p.name.count('.')==1)
    valid=[p for p in files if p.with_suffix('.npz').is_file()]
    coverage=dict(normal_metadata=len(files),missing_npz=[str(p) for p in files if not p.with_suffix('.npz').is_file()],
                  error_files=[str(p) for p in sorted(args.data.glob('*/episode*.error.json'))])
    if args.limit:valid=valid[:args.limit]
    if not valid:raise ValueError('no real scene JSON/NPZ pairs')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[];started=time.monotonic();source_hashes={}
    with args.out.with_suffix('.rows.jsonl').open('x') as stream:
        for path in valid:
            meta=json.loads(path.read_text());source_hashes[str(path)]=sha(path)
            with np.load(path.with_suffix('.npz')) as z:data=dict(z)
            for sample in samples(meta,data,cfg.model):
                if sample['shot']%args.shot_stride:continue
                images=[data[c][sample['shot']] for c in ('head','left','right')];state=data['qpos'][sample['frame']]
                prompts=sample['prompts']+[sample['prompts'][0]]*(5-len(sample['prompts']))
                transformed=[policy._input_transform(dict(eae_serve.raw_observation(images,state,prompt),actions=sample['chunks'][0].copy())) for prompt in prompts]
                actions=np.asarray(transformed[0]['actions'],np.float32)
                if actions.shape!=(50,32) or np.any(actions[:,14:]!=0):raise ValueError('expected real14 followed by zero padding18')
                if not all(np.array_equal(actions,np.asarray(v['actions'],np.float32)) for v in transformed):raise ValueError('prompt changed transformed actions')
                inputs=jax.tree.map(lambda *x:jnp.asarray(np.repeat(np.stack(x),args.draws,axis=0)),*transformed)
                rng=np.random.default_rng(np.random.SeedSequence([meta['seed'],meta['episode'],sample['frame'],7]))
                times=(rng.beta(1.5,1,size=args.draws)*.999+.001).astype(np.float32)
                noise=rng.standard_normal((args.draws,*actions.shape)).astype(np.float32);n=5*args.draws
                error=np.asarray(evaluate(_model.Observation.from_dict(inputs),jnp.asarray(np.broadcast_to(actions,(n,*actions.shape))),
                    jnp.asarray(np.tile(noise,(5,1,1))),jnp.asarray(np.tile(times,5)))).reshape(5,args.draws,2)
                if not np.isfinite(error).all():raise FloatingPointError('nonfinite dual-dimension error')
                values={};draw_values={}
                for column,dims in enumerate((14,32)):
                    values[str(dims)]={kind:float(error[i,:,column].mean()) for i,kind in enumerate(sample['kinds'])}
                    draw_values[str(dims)]={kind:error[i,:,column].tolist() for i,kind in enumerate(sample['kinds'])}
                row=dict(task=meta['task'],episode=meta['episode'],seed=meta['seed'],frame=sample['frame'],shot=sample['shot'],step=sample['step'],
                    prompt=sample['prompts'][0],remaining_frames=meta['steps'][sample['step']]['end']-sample['frame'],
                    errors_by_dims=values,error_draws_by_dims=draw_values,time_draws=times.tolist(),e_true=values['32']['step'],
                    **{f'e_cf_{kind}':values['32'].get(kind) for kind in KINDS},
                    **{f'cf_{kind}_prompt':sample['prompts'][sample['kinds'].index(kind)] if kind in sample['kinds'] else None for kind in KINDS})
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            atomic(args.out.with_suffix('.progress.json'),dict(status='RUNNING',samples=len(rows),last_scene=str(path),elapsed_s=time.monotonic()-started),overwrite=True)
            print(json.dumps(dict(task=meta['task'],episode=meta['episode'],samples=len(rows),elapsed_s=time.monotonic()-started)),flush=True)
    cells=stratified(rows)
    report=dict(summary_metadata(),status='COMPLETE',checkpoint=str(args.checkpoint),variant=args.variant,data=str(args.data),draws=args.draws,
        shot_stride=args.shot_stride,scene_limit=args.limit,dimensions=[14,32],source_coverage=coverage,stratified=cells,all=cells['32/all'],
        rows_sha256=sha(args.out.with_suffix('.rows.jsonl')),source_metadata_sha256=source_hashes,
        formal_source=dict(path=str(args.from_formal),sha256=sha(args.from_formal)) if args.from_formal else None,
        implementation=dict(network_forwards_per_batch=1,reduction='production _mean_flow_error(prediction,target,14/None)',
            source_sha256={str(p):sha(p) for p in (Path(__file__),RUN/'code/pi05/src/openpi/models/pi0.py',HERE/'ck_heldout_eval.py')}),elapsed_s=time.monotonic()-started)
    atomic(args.out,report)
    with args.out.with_suffix('.md').open('x') as f:f.write(markdown(report))
    atomic(args.out.with_suffix('.progress.json'),dict(status='COMPLETE',samples=len(rows),summary=str(args.out)),overwrite=True)
    print(json.dumps(dict(status='COMPLETE',samples=len(rows),out=str(args.out))),flush=True)

def report_existing(args):
    if args.out.exists() or args.out.with_suffix('.md').exists():raise FileExistsError(args.out)
    models={};sources={};metadata={}
    for item in args.input:
        name,sep,text=item.partition('=')
        if not sep or not name or name in models:raise ValueError('input requires unique NAME=PATH')
        path=Path(text)
        rows_path=path if path.suffix=='.jsonl' else path.with_suffix('.rows.jsonl')
        summary_path=Path(str(path)[:-len('.rows.jsonl')]+'.json') if str(path).endswith('.rows.jsonl') else path
        if summary_path.suffix=='.jsonl' or not summary_path.is_file():
            raise ValueError('a completed summary sidecar is required; partial JSONL is not a completed probe')
        original=json.loads(summary_path.read_text())
        if original.get('protocol')==PROTOCOL and original.get('status')!='COMPLETE':raise ValueError('new probe is not complete')
        if original.get('rows_sha256') and original['rows_sha256']!=sha(rows_path):raise ValueError('probe rows hash differs from completed summary')
        rows=[json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
        if original.get('all',{}).get('samples')!=len(rows):raise ValueError('summary sample count differs from rows')
        indexed={key(row):row for row in rows}
        if len(indexed)!=len(rows):raise ValueError('duplicate source sample key')
        models[name]=indexed;sources[name]=dict(path=str(rows_path),sha256=sha(rows_path),summary_path=str(summary_path),summary_sha256=sha(summary_path),source_rows=len(rows))
    common=set.intersection(*(set(rows) for rows in models.values()))
    if not common:raise ValueError('no common sample keys')
    reference=next(iter(models.values()))
    for sample_key in common:
        for indexed in models.values():
            if any(indexed[sample_key].get(field)!=reference[sample_key].get(field) for field in ('prompt',*[f'cf_{kind}_prompt' for kind in KINDS])):
                raise ValueError('paired source instructions differ at '+str(sample_key))
    reports={}
    for name,indexed in models.items():
        selected=[indexed[k] for k in sorted(common)]
        enriched,meta_hash=remaining_rows(selected,args.data);metadata.update(meta_hash)
        cells=stratified(enriched)
        reports[name]=dict(source_rows=len(indexed),paired_rows=len(common),stratified=cells,all=cells['32/all'])
    result=dict(summary_metadata(),status='COMPLETE_32_ONLY' if all(v['stratified']['14/all']['status']=='NOT_MEASURED' for v in reports.values()) else 'COMPLETE_PARALLEL' if all(v['stratified']['14/all']['status']=='COMPLETE' for v in reports.values()) else 'PARTIAL_14',
        models=reports,paired_rows=len(common),sources=sources,source_metadata_sha256=metadata)
    if args.plot_dir:result['plots']=dict(directory=str(args.plot_dir),files=plot_report(result,args.plot_dir))
    atomic(args.out,result)
    with args.out.with_suffix('.md').open('x') as f:f.write(markdown(result))
    print(json.dumps(dict(status=result['status'],models=list(reports),paired_rows=len(common),out=str(args.out))))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--data',type=Path);origin=run.add_mutually_exclusive_group(required=True);origin.add_argument('--checkpoint',type=Path);origin.add_argument('--from-formal',type=Path,help='reuse checkpoint, variant, data and sampling settings from an old summary; still write only new outputs')
    run.add_argument('--variant',choices=('base','check','check_qlora'));run.add_argument('--out',type=Path,required=True)
    run.add_argument('--draws',type=int);run.add_argument('--shot-stride',type=int);run.add_argument('--limit',type=int)
    report=sub.add_parser('report');report.add_argument('--input',nargs='+',required=True);report.add_argument('--data',type=Path,default=HERE/'results/ck_heldout/e0');report.add_argument('--out',type=Path,required=True);report.add_argument('--plot-dir',type=Path,help='optional new PNG/PDF/SVG directory; use a CPU Python with Matplotlib')
    args=parser.parse_args()
    if args.command=='run':
        original=json.loads(args.from_formal.read_text()) if args.from_formal else {}
        def path_from_source(value):
            p=Path(value);return p if p.is_absolute() else RUN/p
        args.checkpoint=args.checkpoint or path_from_source(original['checkpoint'])
        args.variant=args.variant or original.get('variant')
        if args.variant is None:parser.error('--variant is required without --from-formal')
        args.data=args.data or path_from_source(original.get('data',str(HERE/'results/ck_heldout/e0')))
        args.draws=args.draws if args.draws is not None else original.get('draws',8)
        args.shot_stride=args.shot_stride if args.shot_stride is not None else original.get('shot_stride',1)
        args.limit=args.limit if args.limit is not None else original.get('scene_limit',0)
        if args.draws<1 or args.shot_stride<1:parser.error('draws/shot-stride must be positive')
        run_probe(args)
    else:report_existing(args)


if __name__=='__main__':main()
