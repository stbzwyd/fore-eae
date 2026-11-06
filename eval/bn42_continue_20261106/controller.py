"""Existing elastic evaluator, isolated runtime for approved continuation checkpoints."""
import argparse,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2];sys.path.insert(0,str(E/'eval/hard_pool_20261105'))
import hard_queue as q
q.SHARED=E;q.WORK=E/'validation/bn42_continue_20261106/eval_runtime';q.NODE=q.WORK/'nodes'/q.HOST
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 if a.supervise:
  popen=q.subprocess.Popen
  def start(argv,*args,**kw):
   argv=[str(Path(__file__)) if str(x)==str(Path(q.__file__)) else x for x in argv];return popen(argv,*args,**kw)
  q.subprocess.Popen=start;q.supervise()
 elif a.run:q.run()
