"""New jobs only; reuse the existing frozen hard scenes and fixed E0 worker."""
from pathlib import Path
import argparse,importlib.util,json,subprocess
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mainline_hard_protocol',E/'eval/hard_pool_20261105/launch.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--job',required=True);args,_=p.parse_known_args();job=json.loads(Path(args.job).read_text())
 assert job['service']=='scale' and job['interface'] in ['raw_prefix','bottleneck']
 class Routing:
  def __getattr__(self,k):return getattr(subprocess,k)
  def Popen(self,argv,*args,**kw):
   if str(m.HERE/'serve.py') in argv:
    argv=[str(H/'serve.py') if str(x)==str(m.HERE/'serve.py') else x for x in argv]+['--interface',job['interface']]
   return subprocess.Popen(argv,*args,**kw)
 m.subprocess=Routing();return m.main()
if __name__=='__main__':main()
