"""Run approved ready-model blank pairs and the frozen clock expert repair on idle H20 cards."""
from pathlib import Path
import argparse,sys,os
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;sys.path.insert(0,str(E/'eval/hard_pool_20261105'));import hard_queue as q
q.HERE=H;q.ROOT=E;q.SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');q.WORK=q.SHARED/'validation/idle_fill_20261108'/os.environ.get('IDLE_FILL_COHORT','h20');q.NODE=q.WORK/'nodes'/q.HOST
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 if a.supervise:
  old=q.subprocess.Popen
  def start(argv,*args,**kwargs):return old([str(Path(__file__)) if str(v).endswith('/hard_queue.py') else v for v in argv],*args,**kwargs)
  q.subprocess.Popen=start;q.supervise()
 else:q.run()
