"""Exploration E1: unchanged v2+push recipe plus the language condition bridge."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--mode',choices=('inspect','train'),default='inspect')
    p.add_argument('--exp-name',default='explore_e1_bridge_s42')
    p.add_argument('--smoke-steps',type=int,default=0)
    a,unknown=p.parse_known_args(argv)
    if unknown or a.exp_name!='explore_e1_bridge_s42' or a.smoke_steps not in (0,50):
        raise ValueError('Only the named s42 arm and optional 50-step smoke are supported')
    if a.mode!='train':
        os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):os.environ.pop(key)
    if not a.smoke_steps:os.environ.pop('EAE_SMOKE_AUDIT_DIR',None)
    os.environ['EAE_STEPS_DIR']=str(ROOT/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM']=str(ROOT/'features/siglip_base_meanpool/lowdim.npz')
    import eae_config
    eae_config.prepare_imports()
    sys.path.insert(0,str(ROOT/'training/loss_variants'))
    from language_bridge_check_model_20261027 import add_bridge_to_train_config
    original_build=eae_config.build_config
    def build(*args,**kwargs):
        original,config=original_build(*args,**kwargs)
        config=add_bridge_to_train_config(config,base_init=True)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME]=config
        return original,config
    eae_config.build_config=build
    original_prepare=eae_config.prepare_imports
    def prepare():
        original_prepare()
        audit=os.environ.get('EAE_SMOKE_AUDIT_DIR')
        if a.smoke_steps and audit:
            from motion_smoke_audit import install
            install(audit)
    eae_config.prepare_imports=prepare
    fixed=['--mode',a.mode,'--stage','B','--variant','check','--steps','5000','--fsdp-devices','8',
        '--init-params',str(eae_config.CONTROL/'checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'),
        '--schedule','warmup_steps=200','--schedule','peak_lr=1e-5','--schedule','decay_steps=5000','--schedule','decay_lr=1e-6',
        '--exp-name',a.exp_name,'--seed','42','--override','ck_counterfactual_prompt=false','--override','ck_pc_w=0.0',
        '--cf-demos',str(ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'),'--cf-fraction','.25']
    if a.smoke_steps:fixed+=['--smoke-steps',str(a.smoke_steps)]
    # Import model dependencies only after the unchanged launcher paths are set.
    return eae_config.main(fixed)


if __name__=='__main__':main()
