"""Durable exit receipt for one independently named evaluation attempt."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
def identity(pid):
 p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split();return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x])
def main():
 p=argparse.ArgumentParser();p.add_argument('--attempt-dir',type=Path,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',required=True);p.add_argument('--sims',required=True);a=p.parse_args();d=a.attempt_dir;d.mkdir(parents=True,exist_ok=True);cmd=['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(Path(__file__).with_name('launch_h204_r2.py')),'--job',str(a.job),'--gpus',a.gpu,'--sims-per-gpu',a.sims]
 with (d/'native.log').open('x') as log:
  child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8'));(d/'STARTED.json').write_text(json.dumps(dict(pid=os.getpid(),child_pid=child.pid,argv=cmd,started_epoch=time.time(),runner_identity=identity(os.getpid()),child_identity=identity(child.pid)),indent=2)+'\n');rc=child.wait()
 (d/'EXIT.json').write_text(json.dumps(dict(returncode=rc,child_pid=child.pid,finished_epoch=time.time()),indent=2)+'\n');return rc
if __name__=='__main__':raise SystemExit(main())
