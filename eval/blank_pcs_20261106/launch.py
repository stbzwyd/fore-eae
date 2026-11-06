"""Use the mature E1 language intervention with the correct P/C/S policy server."""
import argparse,json,sys,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',default='1');a=p.parse_args();job=json.loads(a.job.read_text())
 assert job['condition'] in ['original','empty']
 original=subprocess.Popen
 def start(argv,*args,**kw):
  argv=list(argv)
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
