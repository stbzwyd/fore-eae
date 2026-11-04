"""H20 namespace/storage adapter; frozen recipe/math remain unchanged."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
sys.path.insert(0, str(SOURCE/'training'))
import eae_config

prepare_original = eae_config.prepare_imports
def prepare():
    prepare_original()
    os.environ['HF_LEROBOT_HOME'] = str(SHARED/'training/h20_public_base_20261026/lerobot')
    os.environ['HF_DATASETS_CACHE'] = str(SHARED/'training/h20_public_base_20261026/hf_datasets_cache')
eae_config.prepare_imports = prepare
eae_config.RUN = SHARED
prepare()
sys.path.insert(0, str(HERE))
import launch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['inspect','train'], default='inspect')
    p.add_argument('--stage', choices=['s1','control'], required=True)
    p.add_argument('--smoke', type=int, choices=[0,20], default=0)
    a = p.parse_args()
    if json.loads((HERE/'RECIPE_DIFF.json').read_text())['status'] != 'PASS':
        raise RuntimeError('Missing CPU recipe comparison')
    manifest = json.loads((HERE/'DEPLOY_SOURCE_SHA256.json').read_text())
    for name, sha in manifest.items():
        if hashlib.sha256((SHARED/name).read_bytes()).hexdigest() != sha:
            raise RuntimeError('Deployed source changed: '+name)
    native = launch.build_launcher(fsdp_devices=4)
    native.B0 = SOURCE.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'
    cfg = native.configure(a.stage)
    assert cfg.batch_size == 64 and cfg.seed == cfg.weight_loader.seed == 43 and cfg.fsdp_devices == 4 and cfg.model.craft_fm_only
    assert cfg.checkpoint_base_dir == str(SHARED/'checkpoints')
    cf = SHARED/'training/cf_demos/dev8_ep0_29_plus_motion_20261026'
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    os.environ.update(EAE_STEPS_DIR=str(SHARED/'eval/step_annotations/clean50'),
                      EAE_LOWDIM=str(SOURCE/'features/siglip_base_meanpool/lowdim.npz'),
                      JAX_COMPILATION_CACHE_DIR=str(SHARED/'cache/jax'),
                      TMPDIR=str(SHARED/'tmp'))
    for path in ['launch_receipts','checkpoints','validation/checkpoints','cache/jax','tmp']:
        (SHARED/path).mkdir(parents=True,exist_ok=True)
    report = dict(stage=a.stage,seed=cfg.seed,query_noise_seed=cfg.weight_loader.seed,batch_size=cfg.batch_size,
        fsdp_devices=cfg.fsdp_devices,num_train_steps=cfg.num_train_steps,
        smoke_steps=a.smoke,exp_name=cfg.exp_name,lr_schedule=repr(cfg.lr_schedule),
        init=cfg.weight_loader.params_path,checkpoint_dir=str(cfg.checkpoint_dir),
        query_mean_path=cfg.weight_loader.query_mean_path,cf_demos=str(cf),cf_fraction=.25,
        base_data=os.environ['HF_LEROBOT_HOME'],cache=os.environ['HF_DATASETS_CACHE'])
    (HERE/f'H20_PLAN_{a.stage}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if a.mode == 'inspect':
        return
    original = eae_config.build_config
    def build(**kwargs):
        baseline,_ = original(**kwargs)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return baseline,cfg
    eae_config.build_config = build
    native.install_observation_adapter()
    native.install_data_adapter()
    args=['--mode','train','--variant','check','--stage','B','--exp-name',cfg.exp_name,
          '--cf-demos',str(cf),'--cf-fraction','.25']
    if a.smoke:
        args += ['--smoke-steps',str(a.smoke)]
    return eae_config.main(args)


if __name__ == '__main__':
    main()
