"""Use the mature E1 language intervention with the correct P/C/S policy server."""
import argparse,json,sys,subprocess,os
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',default='1');a=p.parse_args();job=json.loads(a.job.read_text())
 assert job['condition'] in ['original','empty']
 # The parent already owns the physical host's GPU lease.
 if not os.environ.get('SCALE_EVAL_LOCK_FDS') and os.environ.get('CRAFT_LOCK_FDS'):
  os.environ['SCALE_EVAL_LOCK_FDS']=os.environ['CRAFT_LOCK_FDS']
 original=subprocess.Popen
 def start(argv,*args,**kw):
  argv=list(argv)
  if job.get('server_wrapper') and any(str(v).endswith('/eae_serve.py') for v in argv):
   argv=[job['server_wrapper'] if str(v).endswith('/eae_serve.py') else v for v in argv]
   argv+=['--route',job['server_route']]
  for i,value in enumerate(argv):
   if str(value).endswith('/eae_run.py'):
    argv[i]=str(E/'eval/blind_prompt_20261105/worker.py');argv+=['--prompt-manifest',str(E/'eval/blind_prompt_20261105/MANIFEST.json'),'--prompt-condition',job['condition']];break
  return original(argv,*args,**kw)
 subprocess.Popen=start
 sys.path[:0]=[str(E/'validation/scaleup_20261104'),str(E/'eval')]
 import launch_eval
 sys.argv=[str(E/'validation/scaleup_20261104/launch_eval.py'),'--job',str(a.job),'--gpu',a.gpus]
 return launch_eval.main()
if __name__=='__main__':main()
