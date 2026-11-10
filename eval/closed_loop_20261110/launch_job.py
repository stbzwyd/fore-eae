"""Route approved closure jobs through existing immutable evaluation workers."""
import argparse,json,runpy,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args();d=json.loads(a.job.read_text())
 if d['closure_panel']=='blank80':source=E/'eval/blank_pcs_20261106/launch.py';args=['--gpus',str(a.gpu)]
 elif d['service']=='plain':source=E/'eval/hard_pool_20261105/launch.py';args=['--gpus',str(a.gpu),'--sims-per-gpu','1']
 else:source=E/'eval/coverage_20261109/launch_job.py';args=['--gpu',str(a.gpu)]
 if a.plan:print(json.dumps(dict(source=str(source),job=str(a.job),gpu_started=False)));return
 sys.path.insert(0,str(source.parent));sys.argv=[str(source),'--job',str(a.job),*args];runpy.run_path(str(source),run_name='__main__')
if __name__=='__main__':main()
