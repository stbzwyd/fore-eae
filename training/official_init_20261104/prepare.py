"""Prepare the one authorized official-pi0.5 follow-up, CPU only.

Read checkpoint metadata plus the embedding array; never restore all 3B weights,
never access a GPU, and never start a queue. Outputs are exclusive/idempotent.
"""
import argparse
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
import launch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    path = Path(path)
    if path.exists():
        if path.read_text() != text:
            raise ValueError('Keep the old receipt; use a new output for changed evidence: '+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            f.write(text)


def plain(value):
    if dataclasses.is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str,int,float,bool)) or value is None:
        return value
    if hasattr(value,'__dict__'):
        return dict(type=type(value).__module__+'.'+type(value).__qualname__,attrs=plain(vars(value)))
    return re.sub(r'0x[0-9a-fA-F]+', '<address>', repr(value))


def differences(left, right, key=''):
    if isinstance(left,dict) and isinstance(right,dict):
        return [d for k in sorted(set(left)|set(right))
                for d in differences(left.get(k),right.get(k),key+'.'+k if key else k)]
    return [] if left==right else [dict(field=key, b0_init=left, official_init=right)]


def metadata_tree(root):
    import orbax.checkpoint as ocp
    # _METADATA.write_shape is the per-writer shard, not the full parameter
    # shape for B0's FSDP save. Orbax metadata resolves the stored global array
    # metadata without restoring any tensor values.
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(Path(root))['params']
    tree = {}
    def visit(value, keys=()):
        if isinstance(value,dict):
            for key,item in value.items():visit(item,(*keys,key))
        else:
            key = keys[:-1] if keys[-1]=='value' else keys
            tree['/'.join(key)] = list(value.shape)
    visit(metadata)
    return tree


def source_inventory():
    source = launch.OFFICIAL_PARAMS
    receipt = source.parent/'source_receipt.json'
    downloaded = json.loads(receipt.read_text())
    manifest_path = Path(downloaded['source_manifest'])
    manifest = json.loads(manifest_path.read_text())
    if manifest['source'] != 'gs://openpi-assets/checkpoints/pi05_base/params' or not downloaded['complete']:
        raise ValueError('Not the verified official pi0.5 checkpoint')
    for row in downloaded['files']:
        path = Path(row['path'])
        if not row['verified'] or not path.is_file() or path.stat().st_size != row['size']:
            raise ValueError('Official source file missing or size changed: '+str(path))
    old = launch.CONTROL/'checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'
    a, b = metadata_tree(source), metadata_tree(old)
    if a != b:
        raise ValueError('Official and B0 policy body keys/shapes differ')
    if any(k.startswith(('craft_', 'ck_')) for k in a):
        raise ValueError('Official source unexpectedly contains added experiment parameters')
    needed = ['PaliGemma/llm/embedder/input_embedding','action_in_proj/kernel','action_out_proj/kernel',
              'time_mlp_in/kernel','time_mlp_out/kernel']
    assert all(k in a for k in needed)
    return dict(status='PASS', checkpoint=str(source), official_source=manifest['source'],
                source_receipt=str(receipt), source_receipt_sha256=sha(receipt),
                source_manifest=str(manifest_path), source_manifest_sha256=sha(manifest_path),
                checkpoint_metadata_sha256=sha(source/'_METADATA'),
                policy_leaves=len(a), all_policy_keys_shapes_equal_b0=True,
                body_inherited=['SigLIP','PaliGemma language model','action expert','action input/output projections','time MLP'],
                selected_shapes={k:a[k] for k in needed},
                official_files_stat_checked=len(downloaded['files']), new_full_weight_hash_not_needed=True)


def query_mean():
    import numpy as np
    import tensorstore as ts
    source = launch.OFFICIAL_PARAMS
    key = 'params.PaliGemma.llm.embedder.input_embedding'
    store = ts.open(dict(driver='zarr', kvstore=dict(driver='ocdbt',base=dict(driver='file',path=str(source)+'/')),
                         path=key), open=True, read=True).result()
    shape = tuple(store.shape)
    if shape != (257152,2048):
        raise ValueError('Unexpected official embedding shape '+str(shape))
    total = np.zeros(shape[1],np.float64)
    for start in range(0,shape[0],4096):
        total += np.asarray(store[start:min(start+4096,shape[0])].read().result()).astype(np.float64).sum(axis=0)
    mean = (total/shape[0]).astype(np.float32)
    path = launch.HERE/'query_init_mean_official_pi05.npy'
    if path.exists():
        np.testing.assert_array_equal(np.load(path),mean)
    else:
        with path.open('xb') as f:
            np.save(f,mean)
    b0mean = launch.ROOT/'training/craft_20261031/query_init_mean.npy'
    return dict(status='PASS', source_checkpoint=str(source), tensorstore_key=key,
                embedding_shape=list(shape), method='float64 sum in row chunks4096, divide, float32; same as CraftWeightLoader',
                mean_path=str(path), mean_sha256=sha(path), checkpoint_metadata_sha256=sha(source/'_METADATA'),
                source_is_official_pi05=True, reuses_b0_mean=False,
                max_abs_difference_from_b0_mean=float(np.max(np.abs(mean-np.load(b0mean)))) if b0mean.exists() else None,
                query_initialization='official input embedding mean + Normal(0,0.02^2), numpy seed42; 32skill+32state',
                gpu_used=False, full_policy_arrays_restored=False)


def config_checks():
    ref = launch.import_scale('official_init_b0_reference')
    configs, diffs = {}, {}
    for stage in ('s1','main'):
        old = ref.configure('bottleneck',stage)
        new = launch.configure(stage)
        deltas = differences(plain(old),plain(new))
        allowed = {'exp_name','weight_loader.params_path','weight_loader.query_mean_path'}
        assert {d['field'] for d in deltas} <= allowed, deltas
        assert new.model.pi05 and new.model.craft_fm_only
        assert new.model.craft_skill_queries==new.model.craft_state_queries==32
        assert new.num_train_steps==(1000 if stage=='s1' else 9000)
        assert new.batch_size==64 and new.fsdp_devices==8 and new.seed==42
        assert new.ema_decay==.99 and new.lr_schedule.peak_lr==2.5e-5
        assert repr(new.freeze_filter)=='Nothing()'
        assert new.weight_loader.base_init==(stage=='s1')
        assert Path(new.weight_loader.query_mean_path).parent==launch.HERE
        assert all(getattr(new.model,k)==0 for k in ['ck_nce_w','ck_progress_w','ck_done_w','ck_pc_w'])
        if stage=='s1':assert Path(new.weight_loader.params_path)==launch.OFFICIAL_PARAMS
        else:assert launch.NAMES['s1'] in new.weight_loader.params_path
        configs[stage] = plain(new)
        diffs[stage] = deltas
    return configs, dict(status='PASS',differences_from_b0_bottleneck=diffs,
                         model_optimizer_lr_data_batch_ema_budget_unchanged=True,
                         init_route_only=True,cpu_only=True,gpu_launched=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=launch.HERE/'preparation_20261104')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    inventory=source_inventory();write(args.output/'OFFICIAL_CHECKPOINT.json',inventory)
    print('Official checkpoint metadata agrees with B0 policy body; deriving official query mean on CPU.',flush=True)
    mean=query_mean();write(args.output/'QUERY_INIT.json',mean)
    configs,checks=config_checks();write(args.output/'CPU_CONFIG_CHECK.json',checks)
    data=json.loads(launch.MANIFEST.read_text())
    python=next(p for p in launch.ROOT.parents if p.name=='workspace')/'shared/envs/openpi-fore-v2/bin/python'
    plan=dict(schema_version=1,status='CPU_READY_WAIT_SCALEUP_COMPLETE',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        authorized_model_family='pi0.5',scope='ONE new initialization-route arm, not another structure ablation',
        architecture='32skill+32state query bottleneck, pure FM, full-parameter fine-tuning',
        names=launch.NAMES,official_checkpoint=inventory,data_manifest=str(launch.MANIFEST),
        data_manifest_sha256=sha(launch.MANIFEST),data=data,
        comparator=dict(experiment='scaleup_20261104_bottleneck_s42',stage_steps=9000,total_updates=10000,
            initialization='RoboTwin B0/30000',same_expanded_data=True,same_followup_budget=True,
            interpretation='Initialization-route comparison. B0 carries 30000 previous RoboTwin updates; total lifetime domain training is not matched.'),
        training_seed=42,total_followup_steps=10000,stages=configs,query_initialization=mean,
        predecessor_receipt=str(launch.SCALE/'runtime/EVAL_READY.json'),
        predecessor_requirement='Both current scaleup arms have completed 10000 updates; acquire only idle owned-authorized A100-3 GPUs through external watcher.',
        automatic_queue_started=False,evaluation='Same machine/batch as B0-init bottleneck on frozen scaleup E0/E1 panels; per-task CF exposure unchanged.',
        stage_commands={stage:[str(python),'-u','-B',str(launch.HERE/'launch.py'),'--stage',stage,'--mode','train'] for stage in ('s1','main')})
    write(launch.HERE/'PLAN.json',plan)
    print(json.dumps(dict(status='PASS',plan=str(launch.HERE/'PLAN.json'),new_training_arms=1,gpu_launched=False)))


if __name__=='__main__':
    main()
