"""Finite r2 continuation: idle GPU residual <=128MiB, with no compute or lock conflict.

Training source, recipes, completed phases and original completion paths remain
unchanged. NEW release/keeper retain r2 evidence and supervise only this CPU
coordinator. A GPU compute process is always a conflict, regardless of memory.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

import full_queue_r2 as base

HERE=Path(__file__).resolve().parent
R3=HERE/'full_queue_r3'
WORK=base.WORK  # Existing evaluation watcher requires these completion paths.
PY=base.PY
IDLE_RESIDUAL_MIB=128


class Queue(base.Queue):
    def reserve(self):
        if min(shutil.disk_usage(base.ROOT).free,shutil.disk_usage('/data').free)<150*1024**3:
            self.write('WAIT_DISK',active=None);return False
        handles=[]
        try:
            for gpu in self.plan['gpus']:
                path=base.SHARED/f'gpu{gpu}.lock';path.parent.mkdir(parents=True,exist_ok=True)
                handle=path.open('a');handles.append(handle)
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            args=['nvidia-smi','--id=0,1,2,3']
            rows=subprocess.check_output(args+['--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True,timeout=15)
            apps=subprocess.check_output(args+['--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=15)
            parsed=[x.split(',') for x in rows.splitlines()]
            if (len(parsed)!=4 or {int(x[0]) for x in parsed}!=set(self.plan['gpus']) or
                    any('H20' not in x[2] for x in parsed)):
                raise ValueError('Expected exact authorized H203 GPU0-3')
            uuids={x[1].strip() for x in parsed}
            compute=[line for line in apps.splitlines() if line.split(',')[-1].strip() in uuids]
            self.state['resource_check']=dict(gpu_rows=rows,selected_compute=compute,
                idle_residual_ceiling_mib=IDLE_RESIDUAL_MIB,public_gpu_locks_acquired=True,
                coordinator_revision='r3',utc=base.old.now())
            if compute or any(int(x[3])>IDLE_RESIDUAL_MIB for x in parsed):return False
            self.locks=handles;handles=[];self.state['gpu_before']=rows;return True
        except BlockingIOError:return False
        finally:
            for handle in handles:handle.close()


def prepare():
    if socket.gethostname()!=base.HOST:raise ValueError('H203 only')
    R3.mkdir(exist_ok=True)
    if (R3/'RELEASE.json').exists():raise FileExistsError('r3 source release already exists')
    release=base.old.read(WORK/'RELEASE.json')
    state=base.old.read(WORK/'state.json')
    if state.get('active') is not None or state.get('phase') not in ('WAIT_RESOURCE','WAIT_RUNTIME_REVIEW'):
        raise ValueError('Only an idle r2 coordinator may be continued')
    for entry in state.get('jobs',{}).values():
        if base.old.same(entry.get('identity')) or (entry.get('command') and base.old.find_exact(entry['command'])):
            raise ValueError('An r2 trainer still exists; never interrupt it')
    for name in ('foreofficial_v15native_fm_s42','foreofficial_v15native_aux_s42'):
        if state.get('jobs',{}).get(name,{}).get('status')!='COMPLETE':
            raise ValueError('Preserve already completed matched FM/AUX; no restart')
    base.old.atomic(R3/'STATE_BEFORE_R3.json',state)
    base.old.atomic(R3/'RELEASE_R2_ARCHIVE.json',release)
    updated=dict(release)
    updated['source_sha256']=dict(release['source_sha256'])
    updated['source_sha256'].update({str(Path(__file__)):base.sha(__file__),
        str(WORK/'RELEASE.json'):base.sha(WORK/'RELEASE.json')})
    updated.update(coordinator_revision='r3',created_utc=base.old.now(),
        change='Idle memory ceiling32->128MiB; selected GPU compute remains prohibited; public locks unchanged',
        original_state_path=str(WORK/'state.json'),existing_completed_jobs_unchanged=True,
        training_sources_or_recipes_modified=False)
    base.old.atomic(R3/'RELEASE.json',updated)
    return updated


def supervise():
    command=[PY,'-B','-u',str(Path(__file__)),'--run']
    with (R3/'keeper.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child=base.old.find_exact(command);restarts=[]
        while True:
            state=base.old.read(WORK/'state.json')
            if state.get('phase') in ('COMPLETE','COMPLETE_WITH_FAILURES'):
                base.old.atomic(R3/'keeper.json',dict(status=state['phase'],heartbeat_utc=base.old.now(),pid=os.getpid()));return
            age=time.time()-(WORK/'state.json').stat().st_mtime
            if child and base.old.same(child) and age>1200:
                base.old.signal_exact(child,signal.SIGTERM);time.sleep(2)
                if base.old.same(child):base.old.signal_exact(child,signal.SIGKILL)
                child=None
            if not child or not base.old.same(child):
                child=base.old.find_exact(command)
                if not child:
                    restarts=[x for x in restarts if time.time()-x<3600]
                    if len(restarts)>=5:
                        base.old.atomic(R3/'keeper.json',dict(status='GAVE_UP',heartbeat_utc=base.old.now(),pid=os.getpid()));return
                    restarts.append(time.time())
                    with (R3/f'controller_{time.time_ns()}.log').open('x') as log:
                        process=subprocess.Popen(command,cwd=base.ROOT,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    child=base.old.identity(process.pid)
            base.old.atomic(R3/'keeper.json',dict(status='RUNNING',heartbeat_utc=base.old.now(),pid=os.getpid(),
                keeper=base.old.identity(os.getpid()),controller=child,restarts_last_hour=len(restarts)))
            time.sleep(10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--supervise',action='store_true')
    args=parser.parse_args()
    if sum((args.prepare,args.run,args.supervise))>1:parser.error('Choose one operation')
    if args.prepare:
        value=prepare();print(json.dumps(dict(status='PREPARED_R3',release=str(R3/'RELEASE.json'),release_sha256=base.sha(R3/'RELEASE.json'))));return
    if not (args.run or args.supervise):
        print(json.dumps(dict(status='PLAN',gpu=False,writes=False,source_r2_sha256=base.sha(HERE/'full_queue_r2.py'),
            original_work=str(WORK),idle_residual_ceiling_mib=IDLE_RESIDUAL_MIB,compute_processes_allowed=False,
            completed_phases_not_restarted=['FM','AUX'],excluded_gpu=6)));return
    if not (R3/'RELEASE.json').is_file():raise FileNotFoundError('Prepare r3 source release first')
    return supervise() if args.supervise else Queue(base.old.read(R3/'RELEASE.json')).run()


if __name__=='__main__':raise SystemExit(main())
