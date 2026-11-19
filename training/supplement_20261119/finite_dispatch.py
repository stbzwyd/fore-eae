"""Finite A100-1 chain for the prespecified wrist supplement and matched control."""
from contextlib import ExitStack
from pathlib import Path
import argparse
import fcntl
import math
import os
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / "eval/gpu_pool_20261104"))
import common
sys.path.insert(0, str(E / "eval"))
from eae_launch import clean_environment

WORK = HERE / "runtime"
PYTHON = E.parents[3] / "shared/envs/openpi-fore-v2/bin/python"
HOST = common.HOSTS["a100-1"]
STAGES = ("T1_T2", "T3_smoke", "sup_s42", "ctrl_s42")
CARDS = tuple(range(8))


def write_status(status, **fields):
    common.atomic(WORK / "QUEUE_STATUS.json", dict(status=status, utc=common.utc(), host=HOST,
                  controller_pid=os.getpid(), **fields))


def gpu_files(stack, cards):
    for index in cards:
        lock = common.root() / "host_gpu_locks" / HOST / f"gpu{index}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        handle = stack.enter_context(lock.open("a"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle


def acquire(stack, cards):
    handles = list(gpu_files(stack, cards))
    gpu = common.gpu_snapshot()
    free = [c["index"] for c in gpu["cards"] if c["used_mb"] < 1024 and not c["compute_processes"]]
    if gpu["hostname"] != HOST or any(g not in free for g in cards):
        raise BlockingIOError(f"Selected GPU(s) occupied: verified free {free}")
    return handles, gpu


def command(stage, attempt):
    if stage == "T1_T2":
        return [str(PYTHON), "-Bu", str(HERE / "preflight.py"), "--output", str(attempt / "PREFLIGHT.json")]
    return [str(PYTHON), "-Bu", str(HERE / "launch.py"), "--arm",
            "ctrl_s42" if stage == "ctrl_s42" else "sup_s42", "--mode",
            "smoke" if stage == "T3_smoke" else "train", "--fsdp-devices", "8", "--run-dir", str(attempt)]


def verify(stage, attempt):
    if stage == "T1_T2":
        r = common.read(attempt / "PREFLIGHT.json")
        if r.get("status") != "PASS":
            raise RuntimeError(f"T1/T2 gate failed: {attempt}/PREFLIGHT.json")
        return r
    r = common.read(attempt / "FINISHED.json")
    smoke = stage == "T3_smoke"
    arm = "ctrl_s42" if stage == "ctrl_s42" else "sup_s42"
    if (r.get("status") != "PASS" or r.get("finite") is not True or r.get("arm") != arm
            or r.get("mode") != ("smoke" if smoke else "train") or r.get("steps") != (50 if smoke else 3000)):
        raise RuntimeError(f"Missing or incompatible training completion: {attempt}/FINISHED.json")
    if arm == "sup_s42" and not math.isfinite(float(r["tanh_supp_alpha"])):
        raise RuntimeError(f"Nonfinite gate: {attempt}/FINISHED.json")
    if not smoke and not (Path(r["checkpoint"]) / "_CHECKPOINT_METADATA").is_file():
        raise RuntimeError(f"Final checkpoint missing: {r.get('checkpoint')}")
    return r


def run_stage(stage, cards, handles):
    attempt = WORK / stage / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(parents=True, exist_ok=False)
    argv = command(stage, attempt)
    env = dict(clean_environment(), CUDA_VISIBLE_DEVICES=",".join(map(str, cards)), OMP_NUM_THREADS="1" if stage == "T1_T2" else "8",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="offline",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    env["JAX_PLATFORMS"] = "cuda"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    with (attempt / "stage.log").open("x") as log:
        child = subprocess.Popen(argv, cwd=HERE, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(h.fileno() for h in handles))
        info = dict(stage=stage, cards=list(cards), start_utc=common.utc(), worker=common.identity(child.pid),
                    argv=argv, attempt=str(attempt), log=str(attempt / "stage.log"))
        common.atomic(attempt / "STARTED.json", info)
        while child.poll() is None:
            step = common.read(attempt / "STEP.json")
            write_status("RUNNING", **info, metrics=step)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        common.atomic(attempt / "EXIT.json", dict(returncode=child.returncode, utc=common.utc()))
        if child.returncode:
            raise RuntimeError(f"Stage {stage} exited {child.returncode}. See {attempt}/stage.log")
    receipt = verify(stage, attempt)
    common.atomic(WORK / stage / "PASSED.json", dict(utc=common.utc(), attempt=str(attempt), evidence=receipt))


def watch(gates_only=False, after_gates=False):
    if socket.gethostname() != HOST:
        raise SystemExit("Only registered on A100-1")
    WORK.mkdir(exist_ok=True)
    with (WORK / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if after_gates else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The existing supervisor owns this queue.", flush=True)
            return
        if after_gates and not (WORK / "T1_T2/PASSED.json").is_file():
            raise SystemExit("T1/T2 did not pass: leaving the earlier failure receipt intact")
        stages = STAGES[:1] if gates_only else STAGES
        stage = stages[0]
        try:
            for path in ([PYTHON, HERE / "preflight.py", HERE / "supplement_model.py"] +
                         ([] if gates_only else [HERE / "launch.py"])):
                if not path.is_file():
                    raise FileNotFoundError(path)
            for stage in stages:
                previous = common.read(WORK / stage / "PASSED.json")
                if previous:
                    verify(stage, Path(previous["attempt"]))
                    continue
                # The two eight-GPU training arms run serially. Only one GPU is needed for inference.
                cards = CARDS[:1] if stage == "T1_T2" else CARDS
                with ExitStack() as stack:
                    handles, gpu = acquire(stack, cards)
                    common.atomic(WORK / f"{stage}_ADMISSION.json", gpu)
                    run_stage(stage, cards, handles)
            write_status("GATES_PASSED" if gates_only else "COMPLETE", stage=stage)
        except BlockingIOError as exc:
            write_status("WAIT_FREE_GPU", stage=stage, error=str(exc))
            raise
        except Exception as exc:
            write_status("FAILED", stage=stage, error=str(exc))
            raise


def handoff_eval():
    if socket.gethostname() != HOST:
        raise RuntimeError("The registered evaluation host is A100-1")
    with (WORK / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = common.read(WORK / "QUEUE_STATUS.json")
        if state.get("status") != "COMPLETE":
            common.atomic(WORK / "EVAL_HANDOFF.json", dict(status="NOT_STARTED", utc=common.utc(),
                          training=state.get("status"), step=state.get("stage"), reason=state.get("error")))
            return
        for arm in ("sup_s42", "ctrl_s42"):
            verify(arm, Path(common.read(WORK / arm / "PASSED.json")["attempt"]))
    argv = [str(PYTHON), "-Bu", str(HERE / "eval_queue.py")]
    common.atomic(WORK / "EVAL_HANDOFF.json", dict(status="EXEC", utc=common.utc(), host=HOST,
                  evaluator_pid=os.getpid(), command=argv))
    os.execv(argv[0], argv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--gates-only", action="store_true")
    options.add_argument("--after-gates", action="store_true")
    options.add_argument("--after-training", action="store_true")
    args = parser.parse_args()
    if args.after_training:
        handoff_eval()
    else:
        watch(args.gates_only, args.after_gates)
