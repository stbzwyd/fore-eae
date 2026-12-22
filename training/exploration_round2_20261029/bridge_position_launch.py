"""Fresh matched push recipe with per-action-position language conditioning."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
NAME='explore_bridgepos_s42_20261029'

def recipe(exp,smoke=0):
    p=json.loads((ROOT/'training/motion_a100_20261027/plan.json').read_text())
    a=list(next(r for r in p['recipes'] if r['name']=='motiona100_20261027_v2_push_s42')['argv'][3:])
    a[a.index('--exp-name')+1]=exp
    if smoke:a+=['--smoke-steps',str(smoke)]
    return a

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','train'),default='plan')
    p.add_argument('--exp-name',default=NAME);p.add_argument('--smoke-steps',type=int,choices=(0,50),default=0)
    a=p.parse_args()
    if not re.fullmatch(re.escape(NAME)+r'(?:_smoke50)?(?:_retry[123])?',a.exp_name):p.error('Use the bounded fresh arm')
    args=recipe(a.exp_name,a.smoke_steps)
    files=[Path(__file__),HERE/'bridge_position_model.py',HERE/'gemma_position.py']
    proof=dict(status='PLAN',name=a.exp_name,gpu=False,writes=False,actual_argv=args,seed=42,steps=5000,
        smoke_steps=a.smoke_steps,data='same push82800/.25; no press',initialization='freshB0/30000',
        change='v1 global language projection plus two zero-mean position bases; new projections all zero initialized',
        action_position_is_not_flow_time=True,check_auxiliary_unchanged=True,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    if a.mode=='plan':print(json.dumps(proof,indent=2));return
    for k in list(os.environ):
        if k.startswith('EAE_CF_'):os.environ.pop(k)
    if not a.smoke_steps:os.environ.pop('EAE_SMOKE_AUDIT_DIR',None)
    os.environ['EAE_STEPS_DIR']=str(ROOT/'eval/step_annotations/clean50')
    os.environ['EAE_LOWDIM']=str(ROOT/'features/siglip_base_meanpool/lowdim.npz')
    sys.path.insert(0,str(ROOT/'training'));import eae_config
    eae_config.prepare_imports()
    from bridge_position_model import add_position_bridge
    original=eae_config.build_config
    def build(*args,**kwargs):
        base,config=original(*args,**kwargs)
        config=add_position_bridge(config,base_init=True)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME]=config
        return base,config
    eae_config.build_config=build
    return eae_config.main(args)

if __name__=='__main__':main()
