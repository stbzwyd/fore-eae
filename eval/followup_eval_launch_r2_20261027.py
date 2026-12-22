"""Exact finite followup names, with unchanged ordinary/bridge E0/E1 launch protocol."""
import argparse
import json
from pathlib import Path
import sys

from explore_eval_launch_20261027 import BridgeProxy

HERE=Path(__file__).resolve().parent
MODELS={'motiona100_20261027_v2_push_press_s42':'plain',
        'motiona100_20261027_v2_push_s43':'plain',
        'explore_e1_bridge_s43':'bridge'}
ALLOWED={kind+'_followup20261027_'+model:(kind,service)
         for model,service in MODELS.items() for kind in ('e0','e1')}


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode',choices=('plan','run'),default='plan')
    parser.add_argument('--service',choices=('plain','bridge'),required=True)
    parser.add_argument('--guidance-scale',type=float,default=1.5)
    args,forward=parser.parse_known_args(argv)
    if '--name' not in forward:raise ValueError('Explicit finite followup name is required')
    name=forward[forward.index('--name')+1]
    if name not in ALLOWED:raise ValueError('Only the six authorized followup jobs are accepted')
    kind,service=ALLOWED[name]
    if args.service!=service:raise ValueError('Followup method service differs from its fixed arm')
    if '--arm' not in forward or forward[forward.index('--arm')+1]!=('step' if kind=='e0' else 'fixed'):
        raise ValueError('Followup E0/E1 name and execution arm differ')
    method=dict(service=service,server='explore_e1_bridge_serve_20261027.py' if service=='bridge' else 'eae_serve.py',
                legacy_worker_unchanged=True)
    if args.mode=='plan':
        print(json.dumps(dict(status='PLAN',gpu=False,writes=False,method=method,legacy_argv=forward),indent=2));return
    out=HERE/'results'/name;out.mkdir(parents=True,exist_ok=True);proof=out/'METHOD_SPEC.json'
    if proof.exists():
        if json.loads(proof.read_text())!=method:raise ValueError('Method changed for this immutable result namespace')
    else:
        with proof.open('x') as stream:json.dump(method,stream,indent=2)
    import eae_launch
    if service=='bridge':eae_launch.subprocess=BridgeProxy()
    import g4_eval_h20
    return g4_eval_h20.launch_eval(forward)


if __name__=='__main__':main()
