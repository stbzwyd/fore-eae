"""Opt-in paired endpoint loss launcher. Default PLAN never imports JAX.

No existing model/loader/queue is changed. Train uses the original EAE new-data
root readiness gates; two modes differ only in auxiliary noisy-input coupling.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_actual_launch(config,receipt):
    """Bind auxiliary traces to the actual fresh/smoke checkpoint namespace."""
    name=config.exp_name
    if Path(name).name!=name or name in ('.','..'):raise ValueError('Unsafe actual experiment name')
    trace=ROOT/'validation/loss_common_input_20261026/runs'/name
    trace.mkdir(parents=True,exist_ok=True)
    value=dict(receipt,actual_exp_name=name,actual_steps=config.num_train_steps,
        actual_checkpoint_dir=str(config.checkpoint_dir),auxiliary_trace_dir=str(trace))
    with (trace/'LAUNCH.json').open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    return trace


def require_base_ready():
    base_root=ROOT/'training/h20_public_base_20261026';path=base_root/'BASE_DATA_READY.json'
    if not path.is_file():raise FileNotFoundError('Verified original base dataset is not ready')
    value=json.loads(path.read_text())
    expected='fb47c8d06e17cfeb7d4968a6945ce5700ed54a3b8c19f526a34f2995f516cc14'
    home=base_root/'lerobot';dataset=home/'fore/robotwin2_clean50x50_official_pi05'
    if (value.get('status')!='PASS' or value.get('verified') is not True or
        value.get('episodes')!=2500 or value.get('frames')!=549787 or
        value.get('source_identity_manifest_sha256')!=expected or value.get('dataset_root')!=str(dataset)):
        raise ValueError('Base READY is not the complete frozen original dataset')
    if sha(value['source_identity_manifest_path'])!=expected or sha(value['candidate_identity_manifest_path'])!=value['candidate_identity_manifest_sha256']:
        raise ValueError('Base semantic proof checksum differs')
    journal=ROOT/'transfers/h20_training_public_20261026/conversion_state/commit_journal.jsonl'
    if sha(journal)!=value['base_rebuild_journal_sha256']:raise ValueError('Base committed journal changed')
    rows=[json.loads(line) for line in journal.read_text().splitlines() if line]
    if len(rows)!=2500:raise ValueError('Base commit panel incomplete')
    for index,row in enumerate(rows):
        file=Path(row['parquet']);st=file.stat()
        if (row['episode_index']!=index or not file.resolve().is_relative_to(dataset.resolve()) or
            (st.st_size,st.st_mtime_ns)!=(row['file_bytes'],row['mtime_ns'])):
            raise ValueError('Base committed episode changed')
    return {'path':str(path),'sha256':sha(path),'committed_episodes_rechecked':2500}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('plan','inspect','train'),default='plan')
    p.add_argument('--pair-mode',choices=('paired','common'),required=True)
    p.add_argument('--pair-pack',type=Path,required=True)
    p.add_argument('--pair-weight',type=float,default=.1)
    p.add_argument('--pair-batch-size',type=int,default=8)
    p.add_argument('--exp-name',required=True)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fsdp-devices',type=int,default=8)
    p.add_argument('--init-params',type=Path,default=ROOT.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params')
    p.add_argument('--smoke-steps',type=int,default=0)
    a=p.parse_args(argv)
    if a.pair_weight<0 or a.pair_batch_size<1 or a.steps<1:raise ValueError('Invalid fixed experiment settings')
    if Path(a.exp_name).name!=a.exp_name or a.exp_name in ('.','..'):raise ValueError('Unsafe experiment name')
    pack=a.pair_pack.resolve();meta=pack/'manifest.json'
    sources={str(x.relative_to(ROOT)):sha(x) for x in [Path(__file__),ROOT/'training/loss_variants/common_input_fm.py',ROOT/'training/loss_variants/policy_endpoint.py',ROOT/'training/loss_variants/paired_runtime.py',ROOT/'training/loss_variants/build_same_start_pairs.py']}
    receipt=dict(protocol='paired_endpoint_loss_exploratory_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),mode=a.mode,
        pair_mode=a.pair_mode,pair_pack=str(pack),pair_pack_manifest_sha256=sha(meta) if meta.exists() else None,
        pair_weight=a.pair_weight,pair_batch_size=a.pair_batch_size,main_batch_size=64,steps=a.steps,seed=a.seed,
        initialization=str(a.init_params),source_sha256=sources,
        supervision='Same executed expert positives in both modes; no extra labels in common mode',
        main_data='Original regular step-caption recipe, no full CF frame mixture; identical both modes',
        paired_objective='Masked14D endpoint MSE = same t^2 weighting in BOTH modes',
        primary_comparison='Exploratory matched paired FM vs common-input positive endpoint auxiliary; not a completed method claim',
        high_noise_gate=dict(min_time=.5,max_overlap_sq=4.,off_gate='retain diagonal positive loss in both modes'),
        old_source_modified=False)
    if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,network=False,writes=False,**receipt),indent=2));return 0
    if not meta.is_file():raise FileNotFoundError('Paired source manifest missing')
    manifest=json.loads(meta.read_text())
    if manifest.get('status')!='PASS':raise ValueError('Paired pack not verified')
    if a.mode=='train' and socket.gethostname()!='dsw-256310-866b558db4-kvnfm':raise RuntimeError('New training authorized on H20-3 only')
    if a.mode=='train':
        receipt['verified_base_data']=require_base_ready()
        # Before actual training, require the pack to have independently verified
        # every referenced source file, including full source image arrays.
        datasets=manifest.get('source_datasets',{})
        if not datasets or manifest.get('split')!='train' or manifest.get('protocol')!='same_start_positive_pairs_v1':raise ValueError('Paired full-source training contract missing')
        for source in datasets.values():
            for name in ('images.npy','state.npy','segments.json','summary.json'):
                if source.get(name,{}).get('full_sha_verified_this_build') is not True:raise ValueError('Paired source not fully verified: '+name)
    # Both arms deliberately preserve the old regular main loader settings.
    for name in ('EAE_CF_DEMOS','EAE_CF_FRACTION','EAE_CF_EPISODES'):os.environ.pop(name,None)
    sys.path.insert(0,str(ROOT/'training'))
    import eae_config
    original_import=eae_config.import_script
    def import_variant(name):
        module=original_import(name)
        if name=='train':
            original_main=module.main
            def actual_main(config):
                # eae_config has now applied its smoke name, step count and
                # checkpoint root, and checked against overwriting checkpoints.
                trace=write_actual_launch(config,receipt)
                from paired_runtime import install
                install(module,pack=pack,mode=a.pair_mode,pair_weight=a.pair_weight,pair_batch_size=a.pair_batch_size,trace_dir=trace)
                return original_main(config)
            module.main=actual_main
        return module
    eae_config.import_script=import_variant
    forward=['--mode',a.mode,'--stage','B','--variant','check','--steps',str(a.steps),'--fsdp-devices',str(a.fsdp_devices),
        '--init-params',str(a.init_params),'--exp-name',a.exp_name,'--seed',str(a.seed),
        '--schedule','warmup_steps=200','--schedule','peak_lr=1e-5','--schedule','decay_steps=5000','--schedule','decay_lr=1e-6',
        '--override','ck_counterfactual_prompt=false','--override','ck_pc_w=0.0']
    if a.smoke_steps:forward+=['--smoke-steps',str(a.smoke_steps)]
    # Use existing new-root launcher, preserving its real-data readiness checks.
    new_home=ROOT/'training/h20_public_base_20261026/lerobot';new_cache=new_home.parent/'hf_datasets_cache'
    import eae_data_variant
    sys.argv=[str(ROOT/'training/eae_data_variant.py'),'--mode',a.mode,'--lerobot-home',str(new_home),'--dataset-cache',str(new_cache),'--']+forward
    return eae_data_variant.main()

if __name__=='__main__':main()
