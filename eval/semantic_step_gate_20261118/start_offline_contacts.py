"""Run a verified archive pilot, then fill contact gaps using one idle GPU on A100-2."""
import fcntl
import importlib.util
import json
import os
import signal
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
    if receipt.exists() and json.loads(receipt.read_text()).get("status") in ("PILOT_DIVERGED","RUN_COMPLETE","PAUSED_FOR_GOALSTEP"):
        return
    spec=importlib.util.spec_from_file_location("coverage_pool",E/"eval/coverage_20261109/controller.py")
    pool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    while True:
        verdict_path=W/"EXPERT_ACCEPTANCE.json"
        verdict=json.loads(verdict_path.read_text()).get("status") if verdict_path.exists() else "PENDING"
        first_new=next((W/"runs/reorder").glob("*/*/STARTED.json"),None)
        reserve=verdict not in ("FAIL","ERROR") and first_new is None
        held=[]
        # Verify spare capacity using distinct *acquirable* leases; a lock can be
        # occupied during screen/simulator startup before nvidia-smi sees a job.
        for index in pool.c.gpu_snapshot()["idle_gpu_indices"]:
            try:
                handles=pool.gpu_locks(index)
            except BlockingIOError:
                continue
            held.append((index,handles))
            if len(held)==1+int(reserve):
                break
        idle=set(pool.c.gpu_snapshot()["idle_gpu_indices"])
        eligible=[pair for pair in held if pair[0] in idle]
        if len(eligible)>=1+int(reserve):
            gpu,leases=eligible[-1]
            for index,handles in held:
                if index!=gpu:
                    for handle in handles:
                        handle.close()
            break
        for _,handles in held:
            for handle in handles:
                handle.close()
        mark("WAITING_FOR_FORMAL_REORDER" if reserve and eligible else "WAITING_FOR_IDLE_GPU",
             reserved_for_first_reorder=reserve,seen_idle_and_unlocked=[i for i,_ in eligible],
             expert=verdict,first_reorder_receipt=str(first_new) if first_new else None)
        time.sleep(25)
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
    run("report.py")
    if result["status"]!="MATCHED_PENDING_WINDOW":
        mark("PILOT_DIVERGED",gpu=gpu,first_mismatched_command=result["first_mismatched_command"],
             matched_actions=result["last_matching_command"])
        return
    for terminal_only in (True,False):
        run("offline_contacts.py",*(["--terminal-only"] if terminal_only else []))
        run("offline_compare.py")
        run("report.py")
    mark("RUN_COMPLETE",gpu=gpu)


def detach():
    with (W/"offline_contacts.log").open("a") as log:
        proc=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve())],
                     stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,cwd=E)
    print("waiting/dispatch supervisor",proc.pid)


def upgrade_waiter():
    """Replace only an idle CPU waiter, and keep every already-spawned worker."""
    if socket.gethostname()!="deepx-a100-40g-2":
        raise RuntimeError("unexpected host")
    receipt=W/"OFFLINE_REPLAY_STATUS.json"
    old=json.loads(receipt.read_text())
    if old["status"] not in ("WAITING_FOR_IDLE_GPU","WAITING_FOR_FORMAL_REORDER"):
        print("Existing operation retained",old["status"])
        return
    pid=int(old["controller_pid"])
    proc=Path("/proc")/str(pid)
    expected=str(H/"start_offline_contacts.py").encode()
    if proc.stat().st_uid!=os.getuid() or list(filter(None,(proc/"cmdline").read_bytes().split(b"\x00")))[-1:]!=[expected]:
        raise RuntimeError("old waiter path/owner mismatch")
    os.kill(pid,signal.SIGSTOP)
    try:
        for _ in range(50):
            if any(line.startswith("State:") and "T (" in line for line in (proc/"status").read_text().splitlines()):
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("could not hold existing waiter for inspection")
        old=json.loads(receipt.read_text())
        if old["controller_pid"]!=pid or old["status"] not in ("WAITING_FOR_IDLE_GPU","WAITING_FOR_FORMAL_REORDER") or (proc/"task"/str(pid)/"children").read_text().strip():
            print("Existing operation retained; child or in-flight dispatch detected")
            return
        os.kill(pid,signal.SIGTERM)
    finally:
        os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not proc.exists() or "State:\tZ" in (proc/"status").read_text():
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("waiting supervisor did not exit")
    detach()


if __name__=="__main__":
    if sys.argv[1:]==["--detach"]:
        detach()
    elif sys.argv[1:]==["--upgrade-waiter"]:
        upgrade_waiter()
    else:
        try:
            supervise()
        except Exception as exc:
            mark("ERROR",error=str(exc))
            traceback.print_exc()
            raise
