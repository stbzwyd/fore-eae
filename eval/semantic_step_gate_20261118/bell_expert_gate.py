"""Run the bell-only expert gate before either model receives a bell goalstep."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from suite import E, HERE, OUT, OLD, atomic, now, read, sha

RECEIPT = OUT / "BELL_EXPERT_ACCEPTANCE.json"
TASK = "click_bell"
REQUIRED = 10
VERBS = ["hover", "press", "raise"]


def permitted():
    receipt = read(RECEIPT)
    return (receipt.get("status") == "PASS" and receipt.get("passed") == REQUIRED
            and receipt.get("attempted") == REQUIRED and receipt.get("required") == REQUIRED
            and receipt.get("monitor_sha256") == sha(HERE / "semantic_monitor.py"))


def replay_bells(state):
    from expert_acceptance import load_runtime, replay

    panel = read(OLD / "PANEL.json")["scenes"][TASK][:REQUIRED]
    assert len(panel) == REQUIRED and len({s["seed"] for s in panel}) == REQUIRED
    _, _, official = load_runtime("semantic-click-bell-expert")
    for scene in panel:
        info = dict(episode=scene["episode"], seed=scene["seed"])
        state.update(current=info, utc=now())
        atomic(RECEIPT, state)
        dest = OUT / "bell_expert" / f"episode{scene['episode']:03d}"
        row, trail = replay(official, scene)
        events = row["step_events"]
        verbs = [[c["verb"] for c in event["checks"]] for event in events]
        frames = read(OLD / "experts" / TASK / f"episode{scene['episode']:03d}" / "STEPS.json")["steps"]
        expected_arms = [[f["arm"] for f in step["frames"]] for step in frames]
        actual_arms = [[c["arm"] for c in event["checks"]] for event in events]
        commands = [event["commands"] for event in events]
        ordered = (verbs == [[v] for v in VERBS] and actual_arms == expected_arms
                   and all(a < b for a, b in zip(commands, commands[1:]))
                   and events[1]["checks"][0]["checks"]["this_hand_touched_bell_top"] is True)
        passed = bool(ordered and row["task_success"] and row["pass_gate"])
        atomic(dest / "RESULT.json", dict(row, ordered_named_steps=ordered, bell_gate_passed=passed))
        summary = dict(**info, passed=passed, task_success=row["task_success"], verbs=verbs,
                       commands=commands, blocked_step=row["blocked_step"], result=str(dest / "RESULT.json"))
        if not passed:
            atomic(dest / "BLOCKED_PREDICATES.json", trail)
            if not state["first_failure"]:
                state["first_failure"] = summary
        state["rows"].append(summary)
        state["attempted"] += 1
        state["passed"] += int(passed)
        state.update(utc=now())
        atomic(RECEIPT, state)
    state["status"] = "PASS" if state["passed"] == REQUIRED else "FAIL"


def main():
    if sys.argv[1:] == ["--replay"]:
        state = read(RECEIPT)
        state.update(status="RUNNING", utc=now(), worker_pid=os.getpid(),
                     gpu=os.environ["CUDA_VISIBLE_DEVICES"])
        atomic(RECEIPT, state)
        try:
            replay_bells(state)
        except Exception:
            state.update(status="ERROR", error=traceback.format_exc())
        state.update(utc=now())
        atomic(RECEIPT, state)
        return 0 if state["status"] == "PASS" else 1
    from controller import eae_launch, gpu_pool
    if socket.gethostname() not in {f"deepx-a100-40g-{i}" for i in (1, 2, 3)}:
        raise RuntimeError("Use an authorized A100 node")
    with (OUT / "bell_expert.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if read(RECEIPT).get("status") in ("PASS", "FAIL"):
            return 0
        state = dict(status="WAIT_GPU", utc=now(), host=socket.gethostname(), launcher_pid=os.getpid(),
                     required=REQUIRED, attempted=0, passed=0, first_failure=None, rows=[],
                     monitor_sha256=sha(HERE / "semantic_monitor.py"))
        atomic(RECEIPT, state)
        pool = gpu_pool()
        while True:
            for gpu in pool.c.gpu_snapshot()["idle_gpu_indices"]:
                try:
                    leases = pool.gpu_locks(gpu)
                except BlockingIOError:
                    continue
                try:
                    env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
                    with (OUT / "bell_expert.log").open("a") as log:
                        run = subprocess.run([str(eae_launch.SIM), "-Bu", str(Path(__file__).resolve()),
                                              "--replay"], env=env, cwd=E, stdout=log,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                             pass_fds=[lock.fileno(), *(f.fileno() for f in leases)])
                        if run.returncode and read(RECEIPT).get("status") not in ("FAIL", "ERROR"):
                            state = read(RECEIPT)
                            state.update(utc=now(),status="ERROR",error=f"Expert process exited {run.returncode}")
                            atomic(RECEIPT,state)
                        return run.returncode
                finally:
                    for fd in leases:
                        fd.close()
            time.sleep(8)


if __name__ == "__main__":
    sys.exit(main())
