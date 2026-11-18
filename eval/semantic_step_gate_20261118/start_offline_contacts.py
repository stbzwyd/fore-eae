"""Run a verified archive pilot, then fill contact gaps using one idle GPU on A100-2."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback


H=Path(__file__).resolve().parent
E=H.parents[1]
W=E/"validation/semantic_step_gate_20261118"
sys.path.insert(0,str(E/"eval"))
import eae_launch

PILOT="stepcmd500/expanded_bn/pick_diverse_bottles/episode020"


def mark(status,**details):
    eae_launch.atomic(W/"OFFLINE_REPLAY_STATUS.json",dict(status=status,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                     host=socket.gethostname(),controller_pid=os.getpid(),pilot=PILOT,**details))


def supervise():
    if socket.gethostname()!="deepx-a100-40g-2":
        raise RuntimeError("offline simulation authorized on A100-2")
    lock=(W/"offline_contacts.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    receipt=W/"OFFLINE_REPLAY_STATUS.json"
    if receipt.exists() and json.loads(receipt.read_text()).get("status") in ("PILOT_DIVERGED","RUN_COMPLETE"):
        return
    spec=importlib.util.spec_from_file_location("coverage_pool",E/"eval/coverage_20261109/controller.py")
    pool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    while True:
        for gpu in pool.c.gpu_snapshot()["idle_gpu_indices"]:
            try:
                leases=pool.gpu_locks(gpu)
            except BlockingIOError:
                continue
            if gpu in pool.c.gpu_snapshot()["idle_gpu_indices"]:
                break
            for handle in leases:
                handle.close()
        else:
            mark("WAITING_FOR_IDLE_GPU")
            time.sleep(30)
            continue
        break
    env=eae_launch.sim_environment(eae_launch.clean_environment(),gpu)
    interpreter=str(eae_launch.SIM)
    def run(name,*args):
        cmd=[interpreter,"-B","-u",str(H/name),*args]
        process=subprocess.Popen(cmd,env=env,cwd=E,pass_fds=tuple(x.fileno() for x in leases))
        mark("RUNNING",phase=name,arguments=args,gpu=gpu,child_pid=process.pid)
        if process.wait():
            raise RuntimeError(f"{name} exited {process.returncode}")
    run("offline_contacts.py","--key",PILOT,"--terminal-only")
    result=json.loads((W/"offline_replay"/(PILOT+".json")).read_text())
    run("offline_compare.py")
    if result["status"]!="MATCHED_PENDING_WINDOW":
        mark("PILOT_DIVERGED",gpu=gpu,first_mismatched_command=result["first_mismatched_command"],
             matched_actions=result["last_matching_command"])
        return
    for terminal_only in (True,False):
        run("offline_contacts.py",*(["--terminal-only"] if terminal_only else []))
        run("offline_compare.py")
    mark("RUN_COMPLETE",gpu=gpu)


if __name__=="__main__":
    if sys.argv[1:]==["--detach"]:
        with (W/"offline_contacts.log").open("a") as log:
            proc=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve())],
                         stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,cwd=E)
        print("waiting/dispatch supervisor",proc.pid)
    else:
        try:
            supervise()
        except Exception as exc:
            mark("ERROR",error=str(exc))
            traceback.print_exc()
            raise
