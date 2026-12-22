"""CPU-only paired E1 ctrl/v2 baseline report after both noise replicates finish.

Both replicates stay inside each task/episode scene cluster. These are fixed
trained models and fixed tasks, not a population estimate over training seeds.
"""
import argparse
import datetime as dt
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/recovery_live_20261026/e1_paired'
TASKS=('beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell',
       'handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad')
SCENES={(task,episode) for task in TASKS for episode in range(20)}
RUNS={'reference_r0':'e1h20_s3ctrl_exec25_dev8','reference_r1':'e1r1h20_s3ctrl_exec25_dev8',
      'candidate_r0':'e1h20_s3v2_exec25_dev8','candidate_r1':'e1r1h20_s3v2_exec25_dev8'}


class Waiting(Exception):pass
class Review(Exception):pass


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    try:
        value=json.loads(Path(path).read_text())
        if not isinstance(value,dict):raise ValueError('expected object')
        return value
    except (OSError,ValueError) as error:raise Waiting(f'missing/incomplete {path}: {error}') from error


def load(root):
    arms={};paths=[]
    for role,name in RUNS.items():
        base=Path(root)/name;rep=int(role[-1]);spec=read(base/'spec.json');summary=read(base/'summary.json')
        paths.extend((base/'spec.json',base/'summary.json'))
        expected_exp='s3B_ctrl_5k_g8' if role.startswith('reference') else 's3B_ep0_29_5k_g8'
        checkpoint=Path(spec.get('checkpoint',''))
        if (spec.get('name')!=name or spec.get('arm')!='fixed' or spec.get('execute')!=25 or
            spec.get('variant')!='check' or spec.get('replicate',0)!=rep or
            spec.get('episodes')!=list(range(20)) or len(spec.get('tasks',[]))!=8 or
            set(spec.get('tasks',[]))!=set(TASKS) or checkpoint.name!='5000' or checkpoint.parent.name!=expected_exp or
            any(k in spec for k in ('scene_panel','worker','conditions','budget_min','candidates','select','max_steps'))):
            raise Review(f'{role}: evaluation spec mismatch')
        if summary.get('complete') is not True or summary.get('episodes')!=160 or summary.get('expected')!=160:
            raise Waiting(f'{role}: summary is not complete 160/160')
        rows={}
        for path in sorted(base.glob('*/episode*/result.json')):
            value=read(path);paths.append(path)
            try:scene=(value['task'],value['episode'])
            except KeyError as error:raise Waiting(f'incomplete result: {path}') from error
            if scene not in SCENES or scene in rows or value.get('replicate',rep)!=rep:
                raise Review(f'{role}: scene/replicate mismatch or duplicate: {scene}')
            if path.parent.name!=f'episode{scene[1]:03d}' or path.parent.parent.name!=scene[0]:
                raise Review(f'{role}: scene path mismatch')
            success=value.get('success')
            if type(success) not in (bool,int) or success not in (0,1):
                raise Waiting(f'{role}: no completed binary success label: {path}')
            rows[scene]=int(success)
        if set(rows)!=SCENES:raise Waiting(f'{role}: {len(rows)}/160 scene results')
        arms[role]=rows
    return arms,paths


def statistics(arms,samples=10000):
    import numpy as np
    roles=list(RUNS)
    if set(arms)!=set(roles) or any(set(arm)!=SCENES for arm in arms.values()):
        raise Review('all four complete paired panels are required; no intersection')
    scenes=sorted(SCENES)
    values=np.asarray([[arms[role][scene] for role in roles] for scene in scenes],dtype=int)
    if not np.isin(values,[0,1]).all():raise Review('binary successes required')
    rng=np.random.default_rng(0);boot=np.zeros((samples,4),dtype=np.int64);draw_sha=hashlib.sha256()
    for task in TASKS:
        indices=np.asarray([i for i,scene in enumerate(scenes) if scene[0]==task])
        draws=indices[rng.integers(len(indices),size=(samples,len(indices)))]
        boot+=values[draws].sum(axis=1)
        draw_sha.update(task.encode()+b'\0'+draws.astype('<i8').tobytes())
    reference=boot[:,:2].sum(axis=1);candidate=boot[:,2:].sum(axis=1)
    delta=(candidate-reference)/320
    totals=values.sum(axis=0);d=Fraction(int(totals[2:].sum()-totals[:2].sum()),320)
    lower=float(np.quantile(delta,.05))
    return dict(n_per_model=320,n_scenes=160,replicates_per_scene=2,
                reference_successes=int(totals[:2].sum()),candidate_successes=int(totals[2:].sum()),
                reference_rate=float(totals[:2].sum()/320),candidate_rate=float(totals[2:].sum()/320),
                delta=float(d),exact_delta=str(d),delta_ci95=np.quantile(delta,[.025,.975]).tolist(),
                delta_one_sided95_lower=lower,noninferiority_margin=-.05,
                excludes_decline_below_minus_5pp=lower>-.05,
                reference_ci95=np.quantile(reference/320,[.025,.975]).tolist(),
                candidate_ci95=np.quantile(candidate/320,[.025,.975]).tolist(),
                per_replicate={str(rep):dict(reference_successes=int(totals[rep]),
                  candidate_successes=int(totals[rep+2]),n=160) for rep in (0,1)},
                bootstrap=dict(samples=samples,seed=0,unit=['task','episode'],task_stratified=True,
                  both_replicates_kept_together=True,same_draws_both_models=True,
                  draw_sha256=draw_sha.hexdigest(),numpy_version=np.__version__,ci='percentile95',quantile_method='linear'),
                scope='Fixed two trained models and fixed eight tasks; both noise replicates stay paired. '
                  'No sqrt(2) precision guarantee and no population training-seed variance inference.')


def report(root):
    base=dict(protocol='E1 paired ctrl/v2 baseline320',runs=RUNS,
              created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source_sha256=sha(__file__))
    try:
        arms,paths=load(root)
        before={str(p.resolve()):sha(p) for p in paths}
        stats=statistics(arms)
        after={str(p.resolve()):sha(p) for p in paths}
        if before!=after:raise Review('input provenance changed during check')
        base.update(status='COMPLETE_PAIRED_E1',statistics=stats,input_sha256=before,
                    provenance_manifest_sha256=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest())
    except Waiting as error:base.update(status='WAITING_DATA',reasons=[str(error)])
    except Review as error:base.update(status='WAIT_PROTOCOL_REVIEW',reasons=[str(error)])
    return base


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=ROOT/'eval/results')
    parser.add_argument('--plan',action='store_true')
    args=parser.parse_args(argv)
    if args.plan:
        try:load(args.results_root);status='READY_FOR_CPU_CHECK'
        except Waiting:status='WAITING_DATA'
        except Review:status='WAIT_PROTOCOL_REVIEW'
        print(json.dumps(dict(status=status,runs=RUNS)));return 0
    value=report(args.results_root)
    directory=OUT/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory.mkdir(parents=True,exist_ok=False)
    with (directory/'report.json').open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(value['status']);print('artifacts: '+str(directory));return 0


if __name__=='__main__':raise SystemExit(main())
