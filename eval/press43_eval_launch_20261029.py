"""Exactly authorized press43 E0 rep0/rep1 and standard E1; native rollouts unchanged."""
import argparse,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;EXP='motiona100_20261029_v2_push_press_s43'
JOBS={'e0_press43_20261029_rep0':('step',0),'e0_press43_20261029_rep1':('step',1),'e1_press43_20261029':('fixed',0)}
def method(name):
 kind,rep=JOBS[name]
 return dict(training_experiment=EXP,seed=43,service='plain',server='eae_serve.py',execute=25,eval_noise_replicate=rep,legacy_rollout_unchanged=True,worker='step_eval_noise_rep_20261028.py' if kind=='step' and rep else 'step_eval.py' if kind=='step' else 'eae_run.py',noise_namespace=20261028 if rep else None,baseline='e0_noise20261028_motiona100_20261027_v2_push_s43_rep1' if rep else 'e0_followup20261027_motiona100_20261027_v2_push_s43' if kind=='step' else 'e1_followup20261027_motiona100_20261027_v2_push_s43')
class Proxy:
 def __getattr__(self,name):return getattr(subprocess,name)
 def Popen(self,argv,*args,**kwargs):return subprocess.Popen([str(HERE/'step_eval_noise_rep_20261028.py') if str(x)==str(HERE/'step_eval.py') else x for x in argv],*args,**kwargs)
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode',choices=['plan','run'],default='plan');a,forward=p.parse_known_args()
 def value(flag):return forward[forward.index(flag)+1]
 name=value('--name')
 if name not in JOBS or (value('--arm'),int(value('--replicate')))!=JOBS[name]:raise ValueError('Only exact authorized press43 jobs are supported')
 if Path(value('--checkpoint')).parts[-2:]!=(EXP,'5000'):raise ValueError('Checkpoint identity differs')
 m=method(name)
 if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,writes=False,method=m,legacy_argv=forward)));return
 out=HERE/'results'/name;out.mkdir(exist_ok=True,parents=True);proof=out/'METHOD_SPEC.json'
 if proof.exists():
  if json.loads(proof.read_text())!=m:raise ValueError('Method proof differs')
 else:
  with proof.open('x') as f:json.dump(m,f,indent=2)
 if JOBS[name]==('step',1):
  import eae_launch
  eae_launch.subprocess=Proxy()
 import g4_eval_h20
 return g4_eval_h20.launch_eval(forward)
if __name__=='__main__':main()
