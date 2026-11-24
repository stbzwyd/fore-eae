"""Run the same-scene relation pilot on the node used by its four control panels."""
import argparse
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / "eval/gpu_pool_20261104"))
import common
sys.path.insert(0, str(E / "eval"))
import eae_launch
sys.path.insert(0, str(E / "training/scaleup_20261104"))
from collect_cf import short_scratch

R = HERE / "runtime"
RAW = R / "raw"
JUDGMENT = E / "validation/adaptive_horizon_judgment_20261124/REPORT.json"
JAX = E.parents[3] / "shared/envs/openpi-fore-v2/bin/python"
CARDS = tuple(range(8))


def status(phase, **info):
    common.atomic(R / "PIPELINE.json", dict(phase=phase, utc=common.utc(),
                  host=socket.gethostname(), controller=common.identity(os.getpid()), **info))


@contextmanager
def lease(candidates, whole=False):
    """Use the same host leases as the current evaluation dispatchers."""
    while True:
        with ExitStack() as stack:
            selected = []
            available = {c["index"] for c in common.gpu_snapshot()["cards"] if c["idle"]}
            for gpu in candidates:
                if gpu not in available:
                    continue
                path = common.root() / "host_gpu_locks" / socket.gethostname() / f"gpu{gpu}.lock"
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = stack.enter_context(path.open("a"))
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                selected.append((gpu, fd.fileno()))
                if not whole:
                    break
            if selected and (not whole or len(selected) == len(candidates)):
                available = {c["index"] for c in common.gpu_snapshot()["cards"] if c["idle"]}
                if all(gpu in available for gpu, _ in selected):
                    yield selected
                    return
        time.sleep(25)


def run_command(label, argv, env, leases=()):
    fds = tuple(fd for _, fd in leases)
    child_env = dict(env, CRAFT_LOCK_FDS=",".join(map(str, fds)), PYTHONUNBUFFERED="1")
    out = R / "attempts" / label / str(time.time_ns())
    out.mkdir(parents=True)
    with (out / "worker.log").open("w") as log:
        proc = subprocess.Popen(list(map(str, argv)), cwd=HERE, env=child_env, pass_fds=fds,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        common.atomic(out / "STARTED.json", dict(utc=common.utc(), pid=proc.pid,
                      gpus=[gpu for gpu, _ in leases], argv=list(map(str, argv))))
        rc = proc.wait()
    common.atomic(out / "EXIT.json", dict(utc=common.utc(), rc=rc))
    return rc, out


def collect(seeds):
    remaining = [s for s in seeds if not (RAW / f"seed{s}/result.json").is_file()]
    if not remaining:
        return
    with lease(CARDS) as slots:
        gpu = slots[0][0]
        env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
        scratch = short_scratch(f"relation_cf_20261124_{socket.gethostname()}_{gpu}")
        for key, directory in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"),
                               ("CUDA_CACHE_PATH", "cuda"), ("TORCH_EXTENSIONS_DIR", "torch"),
                               ("XDG_CACHE_HOME", "xdg")):
            folder = scratch / directory
            folder.mkdir(exist_ok=True)
            env[key] = str(folder)
        env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
        rc, out = run_command(f"collect_{remaining[0]}",
                              [eae_launch.SIM, "-Bu", HERE/"collect_seed.py", "--out", RAW,
                               "--seeds", ",".join(map(str, remaining))], env, slots)
        if rc or not all((RAW / f"seed{s}/result.json").is_file() for s in remaining):
            raise RuntimeError(f"Collection failed for {remaining}, see {out}")


def parallel(items, fn):
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fn, item) for item in items]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def eval_cell(job):
    with lease(CARDS) as slots:
        rc, out = run_command("eval_"+job, ["/usr/bin/python3", "-Bu", HERE/"eval.py",
                              "run", job, "--gpu", slots[0][0]], eae_launch.clean_environment(), slots)
        if rc:
            raise RuntimeError(f"Evaluation {job} exited {rc}, see {out}")


def run():
    if socket.gethostname() != common.HOSTS["a100-1"]:
        raise RuntimeError("The four 100-episode control panels were evaluated on A100-1")
    reg = common.read(HERE / "REGISTRATION.json")
    locked_seeds = reg["seeds"]
    while not common.read(JUDGMENT).get("complete", False):
        status("WAIT_PRIORITY_JUDGMENT", waiting_for=str(JUDGMENT), seeds=len(locked_seeds))
        time.sleep(45)
    finished = common.read(JUDGMENT)
    if (finished.get("episodes") != 1200 or finished.get("expected") != 1200
            or finished.get("status") != "COMPLETE"
            or {r["task"] for r in finished["rows"] if r["n"] == 100} != set(reg["priority_tasks"])):
        raise ValueError("The priority completion receipt does not cover all registered tasks")
    status("COLLECT_FIRST_SCENE", seed=locked_seeds[0])
    collect(locked_seeds[:1])
    status("COLLECTING", total=150, raw=str(RAW))
    pending = [s for s in locked_seeds if not (RAW / f"seed{s}/result.json").is_file()]
    parallel([pending[i:i+5] for i in range(0, len(pending), 5)], collect)
    status("CHECKING_DATA")
    env = eae_launch.clean_environment()
    rc, out = run_command("pack", [JAX, "-B", HERE/"pack_gate.py", "--execute"], env)
    if rc == 3 and common.read(R/"DATA_GATE.json").get("status") == "FAIL":
        status("STOPPED_DATA_GATE", details=str(R/"DATA_GATE.json"))
        return
    if rc or common.read(HERE/"pack/DATA_READY.json").get("status") != "PASS":
        raise RuntimeError(f"No verified pack, see {out}")
    trained = HERE / "runs/relation_s42/FINISHED.json"
    if common.read(trained).get("status") != "PASS":
        status("WAIT_EIGHT_IDLE_FOR_TRAIN")
        with lease(CARDS, whole=True) as slots:
            status("TRAINING", run_dir=str(trained.parent))
            train_env = dict(env, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", JAX_PLATFORMS="cuda",
                             XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="8",
                             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="offline")
            rc, out = run_command("train", [JAX, "-Bu", HERE/"train.py", "run"], train_env, slots)
            if rc or common.read(trained).get("status") != "PASS":
                raise RuntimeError(f"No finite finished checkpoint, see {out}")
    status("EVALUATING", reference="ctrl_s42")
    jobs = json.loads(subprocess.check_output(["/usr/bin/python3", "-B", HERE/"eval.py", "list"], text=True))
    parallel(jobs, eval_cell)
    rc, out = run_command("eval_report", [JAX, "-B", HERE/"eval.py", "report"], env)
    score_path = HERE / 'evaluation/RESULTS.json'
    verdict = common.read(score_path).get('status')
    if rc or verdict not in ('PASS', 'FAIL'):
        raise RuntimeError(f"Evaluation report failed, see {out}")
    status("COMPLETE", verdict=verdict, results=str(score_path), eval_report_log=str(out/"worker.log"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "start", "status"])
    args = p.parse_args()
    if args.action == "status":
        print(json.dumps(dict(controller=common.read(R / "PIPELINE.json"),
                              raw_completed=len(list(RAW.glob("seed*/result.json"))),
                              gate=common.read(R/"DATA_GATE.json").get("status")), ensure_ascii=False))
    elif args.action == "start":
        R.mkdir(exist_ok=True)
        with (R / "controller.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-Bu", str(HERE/"pipeline.py"), "run"],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=HERE)
        print(json.dumps({"pid": proc.pid, "host": socket.gethostname()}))
    else:
        R.mkdir(exist_ok=True)
        with (R / "controller.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit("A relation pilot controller already owns the epoch")
            try:
                run()
            except BaseException as exc:
                status("TECHNICAL_ERROR", error=str(exc), traceback=traceback.format_exc())
                raise
