#!/usr/bin/env python3
"""Read-only, paired CRAFT FM decomposition. No optimizer or auxiliary losses.

Checkpoint params are EMA; this is not an exact replay of live training logs.
Padding actions are zero, but their FM velocity target is noise, NOT zero.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import socket
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_MANIFEST = ROOT / 'training/craft_20261102_nan_diagnosis/BATCH_EXPORT.json'


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def split_terms(per_dim):
    """Equal weighting of all32 dimensions, matching the existing FM loss."""
    if len(per_dim) != 32:
        raise ValueError('Expected exactly32 action dimensions')
    real = sum(float(x) for x in per_dim[:14]) / 14
    pad = sum(float(x) for x in per_dim[14:]) / 18
    return dict(real14_mse=real, padding18_mse=pad,
                real14_contribution=real * 14 / 32,
                padding18_contribution=pad * 18 / 32,
                fm32_mse=sum(float(x) for x in per_dim) / 32)


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def compare(first, second, output):
    a, b = [json.loads(Path(p).read_text()) for p in (first, second)]
    for key in ('protocol', 'samples', 'rng_seed', 'noise_repeats', 'train_augmentation'):
        if a[key] != b[key]:
            raise ValueError('Cannot pair incompatible results: ' + key)
    if [r['pair_id'] for r in a['rows']] != [r['pair_id'] for r in b['rows']]:
        raise ValueError('Sample/noise identities differ')
    delta = {k: b['mean'][k] - a['mean'][k] for k in a['mean']}
    result = dict(status='COMPARED', utc=utc(), before=str(first), after=str(second),
                  before_sha256=sha(first), after_sha256=sha(second),
                  n_rows=len(a['rows']), n_unique_samples=len(a['samples']),
                  before_mean=a['mean'], after_mean=b['mean'], delta=delta,
                  decomposition_residual=delta['fm32_mse'] - delta['real14_contribution'] - delta['padding18_contribution'],
                  rows=[dict(pair_id=x['pair_id'], delta={k:y[k]-x[k] for k in a['mean']})
                        for x,y in zip(a['rows'],b['rows'],strict=True)],
                  limitation='Fixed small training-recipe sample; EMA checkpoint difference, not live training log decomposition or robot control accuracy.')
    if delta['fm32_mse'] != 0:
        result['signed_share_of_total_change'] = dict(real14=delta['real14_contribution']/delta['fm32_mse'],
                                                     padding18=delta['padding18_contribution']/delta['fm32_mse'])
    with Path(output).open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


def run(args):
    # Environment is configured before importing JAX or any experiment module.
    os.environ['JAX_PLATFORMS'] = 'cpu' if args.backend == 'cpu' else 'cuda,cpu'
    if args.backend == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(args.cpu_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'
    if hasattr(os,'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,available[:args.cpu_threads])
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()

    def progress(status, **extra):
        record=dict(status=status,utc=utc(),elapsed_s=time.monotonic()-start,**extra)
        write_json(out/'progress.json',record)
        print(json.dumps(record),flush=True)

    try:
        progress('IMPORTING')
        sys.path.insert(0,str(ROOT/'training'))
        import eae_config
        if args.policy_root:
            eae_config.POLICY = Path(args.policy_root).resolve()
        eae_config.prepare_imports()
        spec=importlib.util.spec_from_file_location('fm_split_obj14_launcher',ROOT/'training/craft_20261101_objective_fix/launch.py')
        launcher=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=launcher
        spec.loader.exec_module(launcher)
        original=launcher.build_launcher(False)
        cfg=original.configure('full',smoke=0)
        import jax
        import jax.numpy as jnp
        import numpy as np
        from flax import nnx
        from openpi.models import model as base_model
        device=jax.devices('cpu' if args.backend=='cpu' else 'gpu')[0]
        manifest_path=Path(args.batch_manifest).resolve()
        manifest=json.loads(manifest_path.read_text())
        samples=[]
        data=[]
        for receipt in manifest['batch_receipts']:
            path=manifest_path.parent/'batches'/Path(receipt['path']).name
            if sha(path) != receipt['sha256']:
                raise ValueError('Exported batch checksum mismatch: '+str(path))
            with path.open('rb') as stream:
                obs,actions=pickle.load(stream)
            for i in range(len(actions)):
                if len(samples)>=args.max_samples:
                    break
                index=len(samples)
                samples.append(dict(index=index,batch=path.name,batch_sha256=receipt['sha256'],row=i,
                                    actions_sha256=hashlib.sha256(np.asarray(actions[i]).tobytes()).hexdigest(),
                                    padding_actions_max_abs=float(np.max(np.abs(actions[i,:,14:])))))
                data.append((jax.tree.map(lambda x:x[i:i+1],obs),actions[i:i+1]))
        if not data:
            raise ValueError('No diagnostic samples')
        params_path=Path(args.checkpoint).resolve()
        if params_path.name!='params':
            params_path=params_path/'params'
        metadata={str(p.relative_to(params_path)):sha(p) for p in params_path.glob('*')
                  if p.is_file() and p.stat().st_size < 5_000_000}
        source_paths=[Path(__file__),Path(base_model.__file__),
                      ROOT/'training/loss_variants/craft_model_20261031.py',
                      ROOT/'training/craft_20261101_objective_fix/craft_objective_model_20261101.py']
        info=dict(protocol='craft-fm-split-v1',machine=socket.gethostname(),device=str(device),
                  checkpoint=str(params_path),checkpoint_params_kind='EMA (OpenPI checkpoint params)',
                  checkpoint_metadata_sha256=metadata,source_sha256={str(p):sha(p) for p in source_paths},
                  batch_manifest=str(manifest_path),batch_manifest_sha256=sha(manifest_path),
                  samples=samples,rng_seed=args.seed,noise_repeats=args.noise_repeats,
                  train_augmentation=args.train_augmentation,config=repr(cfg.model),
                  target='u=noise-actions; x=t*noise+(1-t)*actions; padding actions=0 implies padding target=noise',
                  time_distribution='Beta(1.5,1)*0.999+0.001, identical RNG for each matched sample/repeat',
                  limitations=['16 exported training-recipe examples maximum by default; not a held-out task-level panel',
                               'Not exact historical samples; original loader used unseeded adapter randomness',
                               'EMA checkpoint difference, not decomposition of raw-parameter stochastic training logs',
                               'Normalized FM error is not itself robot end-effector precision'])
        write_json(out/'provenance.json',info)
        progress('RESTORING_PARAMS',checkpoint=str(params_path),n_samples=len(data))
        params=base_model.restore_params(params_path,restore_type=np.ndarray)
        params=jax.device_put(params,device)
        model=cfg.model.load(params,remove_extra_params=False)
        model.eval()
        graph,state=nnx.split(model)
        del model,params
        progress('PARAMS_RESTORED_STRICT')

        def forward(state,obs,actions,key):
            model=nnx.merge(graph,state)
            prng,nrng,trng,_=jax.random.split(key,4)
            obs,skill,state_kv,pos=model._prepare(obs,prng,args.train_augmentation)
            noise=jax.random.normal(nrng,actions.shape)
            t=jax.random.beta(trng,1.5,1,actions.shape[:-2])*.999+.001
            mix=t[:,None,None]
            x=mix*noise+(1-mix)*actions
            target=noise-actions
            prediction=model._velocity(obs,skill,state_kv,x,t,pos)
            squared=jnp.square(prediction-target)
            return jnp.mean(squared,axis=(0,1)), t, jnp.mean(squared)

        fn=forward if args.no_jit else jax.jit(forward)
        rows=[]
        with (out/'rows.jsonl').open('x') as stream:
            for sample_id,(obs,actions) in enumerate(data):
                obs,actions=jax.device_put((obs,actions),device)
                for repeat in range(args.noise_repeats):
                    key=jax.random.fold_in(jax.random.fold_in(jax.random.key(args.seed),sample_id),repeat)
                    progress('FORWARD',sample=sample_id,repeat=repeat,completed=len(rows))
                    per_dim,t,direct=jax.device_get(fn(state,obs,actions,key))
                    if not np.isfinite(per_dim).all():
                        raise FloatingPointError('Nonfinite squared FM error')
                    terms=split_terms(per_dim)
                    row=dict(pair_id=f'{sample_id}:{repeat}',sample=sample_id,repeat=repeat,
                             key_data=np.asarray(jax.random.key_data(key)).tolist(),t=float(t[0]),
                             per_dim_mse=np.asarray(per_dim).tolist(),**terms,
                             direct_fm32=float(direct),decomposition_roundoff=terms['fm32_mse']-float(direct))
                    rows.append(row)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                    progress('ROW_COMPLETE',completed=len(rows),total=len(data)*args.noise_repeats,**terms)
        mean={k:sum(r[k] for r in rows)/len(rows) for k in split_terms([0]*32)}
        result=dict(**info,status='COMPLETE',utc=utc(),elapsed_s=time.monotonic()-start,
                    mean=mean,per_dim_mean=np.mean([r['per_dim_mse'] for r in rows],axis=0).tolist(),rows=rows)
        write_json(out/'result.json',result)
        progress('COMPLETE',result=str(out/'result.json'),mean=mean)
    except BaseException:
        progress('FAILED',traceback=traceback.format_exc())
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('run')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--batch-manifest',default=str(DEFAULT_MANIFEST))
    p.add_argument('--backend',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--policy-root')
    p.add_argument('--max-samples',type=int,default=16)
    p.add_argument('--noise-repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261102)
    p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--train-augmentation',action='store_true')
    p.add_argument('--no-jit',action='store_true')
    p=sub.add_parser('compare')
    p.add_argument('--before',required=True)
    p.add_argument('--after',required=True)
    p.add_argument('--output',required=True)
    sub.add_parser('check')
    args=parser.parse_args()
    if args.command=='run':
        if min(args.max_samples,args.noise_repeats,args.cpu_threads)<1:
            parser.error('sample/repeat/thread counts must be positive')
        run(args)
    elif args.command=='compare':
        compare(args.before,args.after,args.output)
    else:
        before=split_terms([1.]*32)
        after=split_terms([2.]*14+[4.]*18)
        assert after['fm32_mse']==3.125
        assert after['real14_contribution']==.875
        assert after['padding18_contribution']==2.25
        assert (after['fm32_mse']-before['fm32_mse']) == .4375+1.6875
        # Zero padded actions imply u=noise, so a perfect noise prediction has0 FM error.
        noise=[-1.,0.,1.]
        assert sum((p-(n-0.))**2 for p,n in zip(noise,noise,strict=True))==0
        print(json.dumps(dict(status='PASS',real_dims=14,padding_dims=18,
                              weighted_decomposition='14/32*real_mse+18/32*padding_mse',
                              padding_target='noise (not0)')))


if __name__=='__main__':
    main()
