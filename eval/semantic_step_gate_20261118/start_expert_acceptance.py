"""Launch one semantic expert replay on an idle, locked A100-2 GPU."""
import fcntl
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / "eval/stepcmd_closedloop_20261117"))
from closed_common import atomic, now, read
sys.path.insert(0, str(E / "eval"))
import eae_launch

OUT = E / "validation/semantic_step_gate_20261118"


def main():
    if socket.gethostname() != "deepx-a100-40g-2":
        raise RuntimeError("Run expert acceptance on the authorized A100-2")
    OUT.mkdir(exist_ok=True, parents=True)
    lock = (OUT / "expert.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Acceptance already active", flush=True)
        return
    if read(OUT / "EXPERT_ACCEPTANCE.json").get("status") in ("PASS", "FAIL"):
        print("Acceptance already finished", flush=True)
        return
    spec = importlib.util.spec_from_file_location("coverage_pool", E / "eval/coverage_20261109/controller.py")
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    for gpu in pool.c.gpu_snapshot()["idle_gpu_indices"]:
        try:
            leases = pool.gpu_locks(gpu)
        except BlockingIOError:
            continue
        fds = [lock.fileno(), *(x.fileno() for x in leases)]
        env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
        with (OUT / "expert.log").open("a") as log:
            child = subprocess.Popen([str(eae_launch.SIM), "-B", "-u", str(HERE / "expert_acceptance.py")],
                env=env, cwd=E, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, pass_fds=fds)
        rec = dict(pid=child.pid, gpu=gpu, host=socket.gethostname(), utc=now(), status="STARTED")
        atomic(OUT / "EXPERT_STARTED.json", rec)
        print(rec, flush=True)
        return
    raise RuntimeError("No idle unlocked GPU")


if __name__ == "__main__":
    main()
