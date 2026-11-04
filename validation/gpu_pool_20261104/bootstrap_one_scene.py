"""One real, claimed hard candidate before enabling a fresh H20 scene node."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED=Path(os.environ.get('FORE_POOL_SHARED_ROOT','/data/yandong.wang/workspace/fore/h20_shared_20261104'))
POOL=SHARED/'validation/gpu_pool_20261104'


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def main():
    p=argparse.ArgumentParser();p.add_argument('--host-key',required=True)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--task',default='click_bell')
    args=p.parse_args();os.umask(0)
    node=POOL/'nodes'/args.host_key
    out=node/'bootstrap_smoke'/f"attempt_{time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())}_{os.getpid()}"
    out.mkdir(parents=True)
    root=SHARED/'validation/hard8_20261104_h20/fresh_scenes'
    status=dict(status='STARTED',host=socket.gethostname(),gpu=args.gpu,task=args.task,
                output=str(out),pid=os.getpid(),started_unix=time.time(),real_campaign='hard8')
    atomic(node/'BOOTSTRAP_SMOKE.json',status)
    handles=[]
    try:
        for path in [POOL/'host_gpu_locks'/socket.gethostname()/f'gpu{args.gpu}.lock',
                     POOL/'scene_claims'/('hard_'+args.task+'.lock')]:
            path.parent.mkdir(parents=True,exist_ok=True)
            handle=path.open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(handle)
        native=root/'runtime'/args.task/'task.lock'
        if native.exists():
            with native.open('a') as handle:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
        row=next([x.strip() for x in line.split(',')] for line in cards.splitlines() if int(line.split(',')[0])==args.gpu)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        if int(row[2])>256 or any(line.split(',')[0].strip()==row[1] for line in apps.splitlines()):
            raise BlockingIOError('Selected GPU is occupied; no process stopped')
        before=read(root/'runtime'/args.task/'progress.json')
        sys.path.insert(0,str(E/'eval'));import eae_launch
        env=eae_launch.sim_environment(eae_launch.clean_environment(),args.gpu)
        cache=out/'cache';cache.mkdir()
        env.update(VK_ICD_FILENAMES='/etc/vulkan/icd.d/nvidia_icd.json',OMP_NUM_THREADS='8',
                   TMPDIR=str(cache),NUMBA_CACHE_DIR=str(cache),MPLCONFIGDIR=str(cache))
        cmd=[str(eae_launch.SIM),'-B','-u',str(E/'eval/gpu_pool_20261104/scene_piece.py'),
             '--campaign','hard','--root',str(root),'--task',args.task]
        with (out/'scene.log').open('a') as log:
            child=subprocess.Popen(cmd,cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   pass_fds=tuple(h.fileno() for h in handles),start_new_session=True)
            status.update(status='RUNNING',child_pid=child.pid,command=cmd)
            atomic(node/'BOOTSTRAP_SMOKE.json',status)
            try:rc=child.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                raise RuntimeError('Owned one-candidate smoke timed out; partial result preserved')
        after=read(root/'runtime'/args.task/'progress.json')
        index=after.get('next_index',0)
        technical_errors=len(after.get('technical_failures',[]))-len(before.get('technical_failures',[]))
        done=rc==0 and index>before.get('next_index',0) and technical_errors==0
        latest=sorted([*after.get('accepted',[]),*after.get('rejected',[])],key=lambda r:r['seed'])[-1:]
        status.update(status='PASS' if done else 'TECHNICAL_FAILURE',exit_code=rc,
                      before_index=before.get('next_index',0),after_index=index,
                      technical_errors=technical_errors,candidate=latest,ended_unix=time.time())
    except Exception:
        status.update(status='TECHNICAL_FAILURE',error=traceback.format_exc(),ended_unix=time.time())
    finally:
        for handle in handles:handle.close()
    atomic(out/'RESULT.json',status);atomic(node/'BOOTSTRAP_SMOKE.json',status)
    print(json.dumps(status,indent=2));return 0 if status['status']=='PASS' else 1


if __name__=='__main__':sys.exit(main())
