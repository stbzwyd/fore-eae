"""NEW bridge-v2 independent E0 noise repetition; all rollout logic stays native."""
import argparse, json, subprocess
from pathlib import Path
from round2_eval_launch_20261029 import CASES, SERVERS, server_ready
HERE=Path(__file__).resolve().parent
NAME='e0_round220261029_bridgepos_rep1'
def method():
 return dict(case='bridgepos',training_experiment=CASES['bridgepos'][0],service='bridgepos',server=str(SERVERS['bridgepos'].relative_to(HERE.parent)),guidance_scale=1.,legacy_rollout_unchanged=True,worker='step_eval_noise_rep_20261028.py',noise_replicate=1,noise_entropy='[43,scene_seed,episode,step,call,20261028,1]',baseline_rep1='e0_noise20261028_motiona100_20261027_v2_push_s42_rep1',execute=25)
class Proxy:
 def __getattr__(self,name):return getattr(subprocess,name)
 def Popen(self,argv,*args,**kwargs):
  replacements={str(HERE/'step_eval.py'):str(HERE/'step_eval_noise_rep_20261028.py'),str(HERE/'eae_serve.py'):str(SERVERS['bridgepos'])}
  return subprocess.Popen([replacements.get(str(x),x) for x in argv],*args,**kwargs)
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode',choices=('plan','run'),default='plan');a,forward=p.parse_known_args()
 def value(flag):return forward[forward.index(flag)+1]
 if value('--name')!=NAME or value('--arm')!='step' or value('--replicate')!='1':raise ValueError('Only the registered bridge-v2 rep1 cohort is authorized')
 if Path(value('--checkpoint')).parts[-2:]!=(CASES['bridgepos'][0],'5000'):raise ValueError('Checkpoint identity differs')
 if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,writes=False,method=method(),legacy_argv=forward)));return
 if not server_ready('bridgepos'):raise ValueError('WAIT_POSITION_SERVER_READY')
 out=HERE/'results'/NAME;out.mkdir(exist_ok=True,parents=True);proof=out/'METHOD_SPEC.json';m=method()
 if proof.exists():
  if json.loads(proof.read_text())!=m:raise ValueError('Existing rep1 method identity differs')
 else:
  with proof.open('x') as f:json.dump(m,f,indent=2)
 import eae_launch
 eae_launch.subprocess=Proxy()
 import g4_eval_h20
 return g4_eval_h20.launch_eval(forward)
if __name__=='__main__':main()
