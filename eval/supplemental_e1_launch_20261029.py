"""Exact four authorized supplemental jobs; bridge service and noise audit only."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
CASES={
 'push_s42_rep1':dict(exp='motiona100_20261027_v2_push_s42',service='plain',rep=1,execute=25,baseline='e1_explore20261027_motiona100_20261027_v2_push_s42'),
 'push_s43_rep1':dict(exp='motiona100_20261027_v2_push_s43',service='plain',rep=1,execute=25,baseline='e1_followup20261027_motiona100_20261027_v2_push_s43'),
 'push_s42_exec10':dict(exp='motiona100_20261027_v2_push_s42',service='plain',rep=0,execute=10,baseline='e1_explore20261027_motiona100_20261027_v2_push_s42'),
 'bridge_s42_exec10':dict(exp='explore_e1_bridge_s42',service='bridge',rep=0,execute=10,baseline='e1_explore20261027_explore_e1_bridge_s42'),
}
SERVERS={'plain':HERE/'eae_serve.py','bridge':HERE/'explore_e1_bridge_serve_20261027.py'}
def method(case):
    row=CASES[case]
    return dict(case=case,**row,server=str(SERVERS[row['service']].relative_to(ROOT)),
        name='e1_supp20261029_'+case,worker='supplemental_e1_worker_20261029.py',
        original_rollout='eae_run.py',horizon=50,denoise_steps=10,physical_budget_unchanged=True,
        panel='dev8 episodes0-19,160',noise_entropy='[42,scene_seed,episode,call] + ([replicate] if replicate else [])')
class Proxy:
    def __init__(self,case):self.case=case
    def __getattr__(self,name):return getattr(subprocess,name)
    def Popen(self,argv,*args,**kwargs):
        replacements={str(HERE/'eae_run.py'):str(HERE/'supplemental_e1_worker_20261029.py')}
        if CASES[self.case]['service']=='bridge':replacements[str(HERE/'eae_serve.py')]=str(SERVERS['bridge'])
        return subprocess.Popen([replacements.get(str(x),x) for x in argv],*args,**kwargs)
def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode',choices=('plan','run'),default='plan');p.add_argument('--case',choices=tuple(CASES),required=True)
    a,forward=p.parse_known_args();row=CASES[a.case]
    value=lambda flag:forward[forward.index(flag)+1]
    if (value('--name')!='e1_supp20261029_'+a.case or value('--arm')!='fixed' or
        value('--replicate')!=str(row['rep']) or value('--execute')!=str(row['execute']) or
        Path(value('--checkpoint')).parts[-2:]!=(row['exp'],'5000')):raise ValueError('Exact supplemental protocol required')
    if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,method=method(a.case),legacy_argv=forward)));return
    out=HERE/'results'/value('--name');out.mkdir(parents=True,exist_ok=True);path=out/'METHOD_SPEC.json';m=method(a.case)
    if path.exists():
        if json.loads(path.read_text())!=m:raise ValueError('Existing method differs')
    else:
        with path.open('x') as f:json.dump(m,f,indent=2)
    import eae_launch
    eae_launch.subprocess=Proxy(a.case)
    import g4_eval_h20
    return g4_eval_h20.launch_eval(forward)
if __name__=='__main__':main()
