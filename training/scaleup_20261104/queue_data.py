"""Finite data chain: AUX03 finishes -> idle locked GPUs -> CF/push -> DATA_READY.

Reuses the existing GPU locks, PID identities and durable command runner. The
default only prints a plan. --supervise is the background entry, --run its child.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
RUNTIME = HERE / "data_runtime"
PRIOR = ROOT / "training/craft_20261102_gpu_recovery/runtime/CURRENT.json"
OWNER = "scaleup_20261104"
spec = importlib.util.spec_from_file_location("scale_data_existing_queue", ROOT/"training/craft_20261031/craft_queue.py")
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
q.RUNTIME = RUNTIME
MANIFEST = ROOT / "validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json"
SIM = ROOT.parents[2] / "benchmarks/envs/robotwin-sim/bin/python"
PY = "/usr/bin/python3"
STAGES = [
    ("dual_sim_probe", [PY, "-u", "-B", str(HERE/"probe_dual_sim.py"), "--gpus", "0,1", "--execute"]),
    ("cf", [PY, "-u", "-B", str(HERE/"collect_cf.py"), "--gpus", "0,1,2,3,4,5,6,7", "--execute"]),
    ("push_prepare", [PY, "-u", "-B", str(HERE/"push_pairs.py"), "prepare"]),
    ("push_collect", [PY, "-u", "-B", str(HERE/"push_pairs.py"), "collect", "--gpus", "0,1,2,3,4,5,6,7", "--execute"]),
    ("push_validate", [PY, "-u", "-B", str(HERE/"push_pairs.py"), "validate"]),
    ("pack", [str(SIM), "-u", "-B", str(HERE/"pack_cf.py"), "--execute"]),
]
ENV_ERRORS = ("modulenotfounderror", "importerror", "connection reset", "connection refused",
              "broken pipe", "no space left", "input/output error", "resource temporarily unavailable",
              "cuda_error", "cuda error", "driver/library", "out of memory", "resource_exhausted",
              "infrastructure_error", "no nvidia", "failed to initialize nvml")


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def progress(message):
    lock = ROOT / "validation/g4_weekend_monitor/progress.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with (ROOT/"docs/G4_PROGRESS.md").open("a") as stream:
            stream.write(f"\n\n### {q.utc()} 扩大数据自动执行\n\n{message}\n")


def prior_complete():
    return read(PRIOR).get("phase") == "TRAINING_COMPLETE"


def drain(started, enabled=True):
    """Shared with the matched training queue; never overwrite another owner."""
    with (q.POLICY.parent/"queue_revision.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        policy = read(q.POLICY)
        current = policy.get("training_drain", {})
        if current.get("owner") != OWNER:
            if not enabled:
                return False
            raise RuntimeError("Scale-up drain is not owned by this campaign")
        current.update(training_started=started, enabled=enabled, updated_utc=q.utc())
        q.atomic(q.POLICY, policy)
    return True


def claim_drain():
    """Only called after AUX03 completion and acquisition of all eight locks."""
    with (q.POLICY.parent/"queue_revision.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not prior_complete():
            raise RuntimeError("AUX03 has not released its queue")
        policy = read(q.POLICY)
        previous = policy.get("training_drain", {})
        if previous.get("owner") != OWNER and previous.get("enabled"):
            raise RuntimeError("Another enabled drain owner still holds the machine")
        policy["training_drain"] = dict(previous, owner=OWNER, enabled=True,
            training_started=False, updated_utc=q.utc(),
            scope="Frozen scale-up CF/push collection, then matched FM/bottleneck training pair")
        q.atomic(q.POLICY, policy)


def stop_owned_runs():
    """Only this queue's verified command process groups, never another job."""
    for directory in (RUNTIME/"jobs").glob("*/*"):
        receipt = read(directory/"STARTED.json")
        if not receipt or (directory/"EXIT.json").exists():
            continue
        group = receipt["owner"]["pid"]
        trainer = read(directory/"TRAINER_PID.json")
        valid = q.alive(receipt["owner"])
        if not valid and trainer:
            try:
                argv = Path(f"/proc/{trainer['pid']}/cmdline").read_bytes().decode().split("\0")[:-1]
                valid = argv == trainer["argv"] and os.getpgid(trainer["pid"]) == group
            except (OSError, KeyError):
                pass
        if valid:
            os.killpg(group, signal.SIGTERM)
            progress(f"数据链终止，仅向本批已核实进程组 {group} 发送SIGTERM，失败与部分数据均保留。")


def check_stage(label):
    manifest = read(MANIFEST)
    if label == "cf":
        result = read(Path(manifest["results_path"])/"COLLECTION_STATUS.json")
        valid = result.get("complete") is True and not result.get("technical_errors", 0)
        valid = valid and not any(row.get("scene_errors", 0) for row in result.get("tasks", []))
        return valid, "infrastructure_error: CF incomplete or technical scene failures"
    if label == "push_collect":
        result = read(HERE/"push_data/COLLECTION_STATUS.json")
        return result.get("complete") is True, "infrastructure_error: push collection incomplete"
    if label == "pack":
        result = read(Path(manifest["combined_cf_path"])/"DATA_READY.json")
        return result.get("status") == "READY", "DATA_READY not produced"
    return True, ""


def selected_cf_command(command):
    """A failed optimization probe falls back to the established single lane."""
    receipt = ROOT/"validation/scaleup_20261104/dual_sim_probe/SELECTION.json"
    result = read(receipt)
    sims = result.get("selected_sims_per_gpu", 1) if result.get("complete") else 1
    if sims not in (1, 2):
        sims = 1
    return [*command, "--sims-per-gpu", str(sims)], sims


def finalize(directory, label):
    receipt = read(directory/"STARTED.json")
    ex = read(directory/"EXIT.json")
    if not ex:
        raise RuntimeError("Command lost its durable exit: " + str(directory))
    valid, detail = check_stage(label)
    output = Path(receipt["log"]).read_text(errors="replace")
    success = ex["returncode"] == 0 and valid
    environment = ex["returncode"] in (-9, -11, -15, 137) or any(x in (output+detail).lower() for x in ENV_ERRORS)
    result = dict(receipt, status="COMPLETE" if success else "FAILED", exit_code=ex["returncode"],
                  environment_failure=environment, postcondition=detail if not valid else "OK", finished_utc=q.utc())
    q.atomic(directory/"TERMINAL.json", result)
    return result


def adopt():
    for directory in sorted((RUNTIME/"jobs").glob("*/*")):
        if (directory/"TERMINAL.json").exists() or not (directory/"STARTED.json").exists():
            continue
        receipt = read(directory/"STARTED.json")
        while q.alive(receipt["owner"]):
            q.state("ADOPTING", stage=directory.parent.name, child=receipt["owner"], log=receipt["log"])
            time.sleep(20)
        finalize(directory, directory.parent.name)


def run_stage(label, command, locks):
    for attempt in range(4):  # Initial attempt plus at most three environment retries.
        directory = RUNTIME/"jobs"/label/f"attempt{attempt}"
        result = read(directory/"TERMINAL.json")
        if not result:
            directory.mkdir(parents=True, exist_ok=True)
            log = directory/"command.log"
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="1", CRAFT_LOCK_FDS=",".join(str(h.fileno()) for h in locks))
            runner = [PY,"-u","-B",str(HERE/"train_runner.py"),"--directory",str(directory),"--",*command]
            with log.open("a") as stream:
                child = subprocess.Popen(runner, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    cwd=ROOT, env=env, pass_fds=tuple(h.fileno() for h in locks), start_new_session=True)
                receipt = dict(owner=q.identity(child.pid), command=command, log=str(log), started_utc=q.utc())
                q.atomic(directory/"STARTED.json",receipt)
                progress(f"数据阶段 {label} attempt{attempt} 启动，PID {child.pid}；日志 `{log.relative_to(ROOT)}`。")
                while child.poll() is None:
                    q.state("RUNNING",stage=label,attempt=attempt,child=receipt["owner"],log=str(log))
                    time.sleep(20)
            result = finalize(directory,label)
            progress(f"数据阶段 {label} attempt{attempt} {result['status']}，exit={result['exit_code']}。")
        if result["status"] == "COMPLETE":
            return
        if not result["environment_failure"] or attempt == 3:
            raise RuntimeError(f"Data stage {label} stopped after attempt{attempt}: {result['postcondition']}; see {result['log']}")
        progress(f"{label} 为环境类故障，将进行第 {attempt+1}/3 次重试；保留前一尝试。")


def acquire_nightly(gpus):
    if not admission.allow_new_work():
        return None
    handles = q.acquire(gpus)
    if handles is not None and not admission.allow_new_work():
        for handle in handles:
            handle.close()
        return None
    return handles


def run():
    if socket.gethostname() != "deepx-a100-40g-3":
        raise RuntimeError("Data queue is scoped to A100-3")
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/"queue.lock").open("a") as queue_lock:
        fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read(RUNTIME/"CURRENT.json").get("phase") == "DATA_READY":
            return
        adopt()
        handles = None
        while handles is None:
            if not prior_complete():
                q.state("WAIT_AUX03_COMPLETE",prior=str(PRIOR),prior_phase=read(PRIOR).get("phase"))
            else:
                handles = acquire_nightly(list(range(8)))
                if handles is None:
                    window = admission.decision()
                    q.state('WAIT_ALL8_FREE' if window['allowed'] else 'WAIT_NIGHT_WINDOW',
                            admission=window)
            if handles is None:
                time.sleep(20)
        try:
            claim_drain()
            progress("AUX03已完成且8卡均空闲；扩大数据链取得既有GPU锁，drain转交scaleup_20261104。")
            for label,command in STAGES:
                if label == "cf":
                    command, sims = selected_cf_command(command)
                    progress(f"双仿真小样本测试已结束，正式CF采集使用每卡{sims}进程；选择和失败原件见validation/scaleup_20261104/dual_sim_probe。")
                if label == "dual_sim_probe":
                    try:
                        run_stage(label,command,handles)
                    except Exception as exc:
                        # A throughput optimization is never a data/learning gate.
                        receipt=ROOT/"validation/scaleup_20261104/dual_sim_probe/SELECTION.json"
                        if not receipt.exists():
                            q.atomic(receipt,dict(complete=True,selected_sims_per_gpu=1,status="fallback_one",reason=repr(exc),utc=q.utc()))
                        progress("双仿真测试故障已保留，退回每卡1进程继续采集："+repr(exc))
                else:
                    run_stage(label,command,handles)
            ready = Path(read(MANIFEST)["combined_cf_path"])/"DATA_READY.json"
            q.state("DATA_READY",ready_receipt=str(ready),drain_owner=OWNER)
            progress(f"扩大数据全部完成：`{ready.relative_to(ROOT)}`。释放本批GPU锁，保留drain给FM/瓶颈训练对接续。")
        finally:
            for handle in handles:
                handle.close()


def supervise():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress("扩大数据看门狗已启动等待；AUX03未TRAINING_COMPLETE前不改drain、不取得GPU锁。")
        for attempt in range(4):
            if read(RUNTIME/"CURRENT.json").get("phase") in ("DATA_READY","NEEDS_ATTENTION"):
                return
            with (RUNTIME/f"controller_{attempt}_{time.time_ns()}.log").open("x") as log:
                child = subprocess.Popen([PY,"-u","-B",str(Path(__file__)),"--run"],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                born=time.time();who=q.identity(child.pid)
                while child.poll() is None:
                    q.atomic(RUNTIME/"SUPERVISOR.json",dict(owner=q.identity(os.getpid()),child=who,
                             status="RUNNING",attempt=attempt,utc=q.utc()))
                    current=read(RUNTIME/"CURRENT.json")
                    stamp=datetime.datetime.fromisoformat(current["utc"]).timestamp() if current.get("utc") else born
                    if time.time()-max(born,stamp)>1200:
                        progress("扩大数据控制器心跳超过20分钟，仅重启控制器并收养已有runner，不重复生成。")
                        if q.alive(who):os.kill(who["pid"],signal.SIGTERM)
                        child.wait(timeout=60);break
                    time.sleep(20)
                if child.returncode==0:
                    q.atomic(RUNTIME/"SUPERVISOR.json",dict(status="COMPLETE",utc=q.utc()))
                    return
        stop_owned_runs();drain(False,False)
        q.state("NEEDS_ATTENTION",reason="Controller restart limit reached")
        progress("扩大数据控制器重启达到3次上限；停止本批拥有的作业，释放drain，原件保留。")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--run",action="store_true")
    group.add_argument("--supervise",action="store_true")
    args=parser.parse_args()
    if args.supervise:
        supervise()
    elif args.run:
        try:
            run()
        except Exception:
            error=traceback.format_exc()
            # A crash with a surviving durable runner is adopted by supervisor.
            active=any(q.alive(read(p).get("owner",{})) for p in (RUNTIME/"jobs").glob("*/*/STARTED.json"))
            if not active:
                stop_owned_runs();drain(False,False)
            q.state("RECOVERABLE_CONTROLLER" if active else "NEEDS_ATTENTION",error=error)
            progress("扩大数据队列异常，日志和所有场景原件保留：\n```\n"+error+"\n```")
            raise
    else:
        print(json.dumps(dict(status="PREPARED_NOT_STARTED",prior=str(PRIOR),prior_phase="TRAINING_COMPLETE",
            gpu_locks="all8 after prior complete",drain_owner=OWNER,stages=STAGES,
            environment_retries=3,background_entry="queue_data.py --supervise"),indent=2))
