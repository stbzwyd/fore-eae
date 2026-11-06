"""Independent supporting E1 queue; held8 E0 and bn checkpoint jobs go first."""
import argparse,sys,socket
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;sys.path.insert(0,str(E/'eval/hard_pool_20261105'));import hard_queue as q
q.HERE=H;q.ROOT=E;q.SHARED=E
q.WORK=(Path('/data/yandong.wang/workspace/fore/h20_shared_20261104') if socket.gethostname().startswith('dsw-') else E)/'validation/blank_pcs_20261106'
q.NODE=q.WORK/'nodes'/q.HOST
free=q.free_cards
# Do not take the next card while the headlining E0 has a ready pending job.
def lower_priority():
 if q.HOST.startswith('a100-'):
  for p in (E/'validation/unseen_e0_20261106/nodes').glob('*/CURRENT.json'):
   x=q.read(p)
   if x.get('host')==q.HOST and any(v.get('status')=='PENDING' for v in x.get('jobs',{}).values()):return []
 else:
  p=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results/sep2x2dev_20261105_c_e1_r0/summary.json')
  if not q.read(p).get('complete'):return []
 return free()
q.free_cards=lower_priority
native_popen=q.subprocess.Popen
def run_in_existing_namespace(argv,*args,**kw):
 if q.HOST=='h20-4' and str(H/'launch.py') in list(map(str,argv)):
  argv=['bash','/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh','h20-4',*argv]
 return native_popen(argv,*args,**kw)
q.subprocess.Popen=run_in_existing_namespace
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 if a.supervise:
  original=q.subprocess.Popen
  def start(argv,*args,**kw):return original([str(Path(__file__)) if str(x).endswith('/hard_queue.py') else x for x in argv],*args,**kw)
  q.subprocess.Popen=start;q.supervise()
 else:q.run()
