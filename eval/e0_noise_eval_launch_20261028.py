"""Exact whitelist for three authorized independent-noise E0 repetitions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
HERE = Path(__file__).resolve().parent
MODELS = {'motiona100_20261027_v2_push_s42': 'plain',
          'motiona100_20261027_v2_push_s43': 'plain',
          'explore_e1_bridge_s43': 'bridge'}
NAMES = {'e0_noise20261028_' + model + '_rep1': service for model, service in MODELS.items()}

def method(service):
    return dict(service=service, server={'plain':'eae_serve.py', 'bridge':'explore_e1_bridge_serve_20261027.py'}[service],
                legacy_worker_unchanged=False, legacy_rollout_unchanged=True,
                worker='step_eval_noise_rep_20261028.py', noise_replicate=1,
                noise_entropy='[43,scene_seed,episode,step,call,20261028,1]')

class Proxy:
    def __init__(self, service): self.service=service
    def __getattr__(self, name): return getattr(subprocess, name)
    def Popen(self, argv, *args, **kwargs):
        replacements={str(HERE/'step_eval.py'): str(HERE/'step_eval_noise_rep_20261028.py')}
        if self.service=='bridge': replacements[str(HERE/'eae_serve.py')]=str(HERE/'explore_e1_bridge_serve_20261027.py')
        return subprocess.Popen([replacements.get(str(x), x) for x in argv], *args, **kwargs)

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode', choices=('plan','run'), default='plan');p.add_argument('--service', choices=('plain','bridge'), required=True)
    a, forward=p.parse_known_args()
    def value(flag): return forward[forward.index(flag)+1]
    name=value('--name')
    if NAMES.get(name)!=a.service or value('--arm')!='step' or value('--replicate')!='1':
        raise ValueError('Only exact registered rep1 E0/service pairs are authorized')
    expected=name[len('e0_noise20261028_'):-len('_rep1')]
    if Path(value('--checkpoint')).parts[-2:] != (expected, '5000'):
        raise ValueError('Replicate checkpoint identity differs')
    if a.mode=='plan':
        print(json.dumps(dict(status='PLAN', gpu=False, writes=False, method=method(a.service), legacy_argv=forward)));return
    out=HERE/'results'/name;out.mkdir(parents=True, exist_ok=True);proof=out/'METHOD_SPEC.json';m=method(a.service)
    if proof.exists():
        if json.loads(proof.read_text())!=m: raise ValueError('Existing method proof differs')
    else:
        with proof.open('x') as f: json.dump(m, f, indent=2)
    import eae_launch
    eae_launch.subprocess=Proxy(a.service)
    import g4_eval_h20
    g4_eval_h20.launch_eval(forward)
if __name__=='__main__': main()
