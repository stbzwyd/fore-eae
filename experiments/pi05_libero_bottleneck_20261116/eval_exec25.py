"""Evaluate the existing LIBERO bottleneck with a fixed prediction and execution horizon."""

import argparse
from collections import Counter
import dataclasses
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

from eval_after_train import FINAL, SIM_PYTHON, simulator_environment
from finite_chain import HERE, PYTHON, acquire

OUT = HERE / "eval_exec25_20261221"
REPORT = HERE.parents[2] / "log/LIBERO_EXEC25_20261221.md"
SOURCES = {"libero": HERE / "eval40x10", "libero_plus": HERE / "eval_plus"}
EXPECTED = {"libero": 400, "libero_plus": 10030}
MODEL = "bottleneck"
HORIZON = 25
REPLAN = 25


def write_atomic(path, content):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)


class Panel:
    def __init__(self, name):
        self.name = name
        self.out = OUT / name
        self.out.mkdir(exist_ok=True)
        source = SOURCES[name]
        manifest = (source / "scenes.json").read_text()
        digest = hashlib.sha256(manifest.encode()).hexdigest()
        if name == "libero_plus":
            receipt = json.loads((source / "PANEL_READY.json").read_text())
            assert receipt["scenes_sha256"] == digest
        saved = self.out / "scenes.json"
        if saved.exists():
            assert saved.read_text() == manifest
        else:
            write_atomic(saved, manifest)
        self.expected = {}
        for index, row in enumerate(json.loads(manifest)):
            suite, task = row["suite"], row["task_index"]
            for episode, initial in enumerate(row["initial_state_sha256"]):
                suffix = f"{suite}/{task}.json" if name == "libero_plus" else f"{suite}/{task}/{episode}.json"
                assert suffix not in self.expected
                self.expected[suffix] = (suite, task, episode, initial, index, row)
        assert len(self.expected) == EXPECTED[name]
        self.totals = Counter()
        self.paired_baseline = Counter()
        self.current = Counter()
        self.successes = Counter()
        self.prior = {}
        self.done = set()
        for suffix, item in self.expected.items():
            path = source / MODEL / suffix
            prior = self.read_row(path, item, 10, 5)
            self.prior[suffix] = prior
            for group in self.groups(item):
                self.totals[group] += 1

    def groups(self, item):
        suite, _, _, _, _, task = item
        return "全部", suite, task["category"] if self.name == "libero_plus" else task["task"]

    @staticmethod
    def read_row(path, item, horizon, execution):
        suite, task, episode, initial, index, spec = item
        row = json.loads(path.read_text())
        if (row["model"] != MODEL or row["task"] != spec["task"] or row["suite"] != suite
                or row["task_index"] != task or row["episode"] != episode
                or row["initial_state_sha256"] != initial or row["reset_seed"] != 7
                or row["noise_seed"] != [7, index, episode] or type(row["success"]) is not bool
                or row.get("action_horizon", 10) != horizon or row.get("replan_steps", 5) != execution):
            raise ValueError(f"Episode does not match its frozen protocol: {path}")
        return row

    def refresh(self):
        root = self.out / MODEL
        for path in root.glob("libero_*/**/*.json"):
            suffix = path.relative_to(root).as_posix()
            if suffix in self.done:
                continue
            item = self.expected[suffix]
            row = self.read_row(path, item, HORIZON, REPLAN)
            if row["renderer"] != self.prior[suffix]["renderer"]:
                raise ValueError(f"Renderer differs from the original evaluation: {path}")
            for group in self.groups(item):
                self.current[group] += 1
                self.successes[group] += row["success"]
                self.paired_baseline[group] += self.prior[suffix]["success"]
            self.done.add(suffix)


def report(stage, panels, **extra):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status = {
        "status": stage, "utc": now, "controller_pid": os.getpid(),
        "checkpoint": str(FINAL), "train_horizon": 10, "action_horizon": HORIZON,
        "replan_steps": REPLAN,
        "panels": {panel.name: {"completed": len(panel.done), "total": EXPECTED[panel.name],
                                "successes": panel.successes["全部"]} for panel in panels},
        **extra,
    }
    write_atomic(OUT / "STATUS.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    lines = [f"# CORD 在 LIBERO 与 LIBERO-Plus 预测 {HORIZON} 步、执行 {REPLAN} 步", "",
             f"更新时间 {now}。状态 `{stage}`。", "",
             f"使用同一个 30k LIBERO 双路 checkpoint。原评测预测 10 步、执行 5 步。本轮预测 {HORIZON} 步、执行前 {REPLAN} 步再重规划。沿用冻结初态、原指令、渲染器和每场噪声种子。", ""]
    if extra.get("plus_requires_improvement"):
        gate = extra.get("plus_gate")
        if gate is None:
            lines.extend(["标准 LIBERO 全部 400 场跑完后，只有成功数高于执行 5 步的同场基线才启动 LIBERO-Plus。", ""])
        else:
            decision = "进入 LIBERO-Plus" if gate["passed"] else "本轮到此结束"
            lines.extend([f"标准 LIBERO 已完成，执行 {REPLAN} 步成功 {gate['successes']} / {gate['episodes']}，"
                          f"执行 5 步成功 {gate['baseline_successes']} / {gate['episodes']}。{decision}。", ""])
    for panel in panels:
        lines.extend([f"## {'LIBERO' if panel.name == 'libero' else 'LIBERO-Plus'}", "",
                      f"| 分组 | 已测 / 计划 | 原评测同场成功数和成功率 | 执行 {REPLAN} 步成功数和成功率 | 同场差值 |",
                      "|---|---:|---:|---:|---:|"])
        for group, total in panel.totals.items():
            hits, n, old = panel.successes[group], panel.current[group], panel.paired_baseline[group]
            old_cell = f"{old}（{100 * old / n:.2f}%）" if n else "—"
            current_cell = f"{hits}（{100 * hits / n:.2f}%）" if n else "—"
            delta = f"{100 * (hits - old) / n:+.2f} pp" if n else "—"
            lines.append(f"| {group} | {n} / {total} | {old_cell} | {current_cell} | {delta} |")
        lines.append("")
    write_atomic(REPORT, "\n".join(lines) + "\n")


def simulator(name, gpu, fd):
    out = OUT / name
    if name == "libero_plus":
        from eval_plus_rollout import simulate
        simulate(MODEL, gpu, fd, 8, None, out=out, action_horizon=HORIZON, replan_steps=REPLAN)
    else:
        from eval_libero_rollout import simulate
        simulate(MODEL, gpu, fd, out=out, action_horizon=HORIZON, replan_steps=REPLAN)


def worker(name, gpu):
    from eval_after_train import policy_config
    cfg = policy_config(MODEL)
    from openpi.policies.policy_config import create_trained_policy
    from openpi_client import msgpack_numpy
    from eval_plus_rollout import plus_environment

    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, action_horizon=HORIZON))
    policy = create_trained_policy(cfg, FINAL)
    env = simulator_environment(gpu)
    if name == "libero_plus":
        env = plus_environment(env)
    parent, child = Pipe(duplex=True)
    with child:
        sim = subprocess.Popen([str(SIM_PYTHON), "-Bu", __file__, "simulator", name, str(gpu),
                                str(child.fileno()), "--horizon", str(HORIZON), "--execute", str(REPLAN)],
                               env=env, pass_fds=(child.fileno(),))
    print(f"{name} GPU {gpu} predicts {cfg.model.action_horizon}, executes {REPLAN}, simulator {sim.pid}",
          flush=True)
    try:
        with parent:
            while True:
                try:
                    payload = parent.recv_bytes()
                except EOFError:
                    break
                item = msgpack_numpy.unpackb(payload)
                actions = policy.infer(item["observation"], noise=item["noise"])["actions"]
                parent.send_bytes(msgpack_numpy.packb(actions))
    except BaseException:
        if sim.poll() is None:
            sim.terminate()
        raise
    finally:
        result = sim.wait()
    if result:
        raise RuntimeError(f"Simulator exited with code {result}")


def run_panel(panel, panels, handles, **status_details):
    from eval_plus_dispatch import stop_owned
    if len(panel.done) == EXPECTED[panel.name]:
        return
    jobs = {}
    try:
        for gpu in range(8):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_MEM_FRACTION=".65",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled")
            env.pop("JAX_PLATFORMS", None)
            with (panel.out / f"gpu{gpu}.log").open("a") as logfile:
                jobs[gpu] = subprocess.Popen([PYTHON, "-Bu", __file__, "worker", panel.name, str(gpu),
                                              "--horizon", str(HORIZON), "--execute", str(REPLAN)],
                                             env=env, stdin=subprocess.DEVNULL, stdout=logfile,
                                             stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=tuple(h.fileno() for h in handles))
        while True:
            failed = {gpu: p.returncode for gpu, p in jobs.items() if p.poll() not in (0, None)}
            if failed:
                raise RuntimeError(f"{panel.name} failed on shards {failed}, see per-GPU logs")
            panel.refresh()
            report("RUNNING", panels, active=panel.name, worker_pids={k: p.pid for k, p in jobs.items()},
                   **status_details)
            if all(p.poll() is not None for p in jobs.values()):
                break
            time.sleep(15)
        panel.refresh()
        if len(panel.done) != EXPECTED[panel.name]:
            raise RuntimeError(f"{panel.name}: incomplete panel after the last worker exited")
    finally:
        stop_owned(jobs)


def run_with_gpus(batch, panels, **status_details):
    pending = [panel for panel in batch if len(panel.done) < EXPECTED[panel.name]]
    if not pending:
        return
    report("WAIT_EIGHT_FREE_A100", panels, **status_details)
    handles = acquire()
    while not handles:
        time.sleep(15)
        handles = acquire()
    try:
        for panel in pending:
            run_panel(panel, panels, handles, **status_details)
    finally:
        for handle in handles:
            handle.close()


def load_panel(name):
    panel = Panel(name)
    panel.refresh()
    return panel


def plus_gate(libero):
    episodes = len(libero.done)
    if episodes != EXPECTED["libero"]:
        raise RuntimeError("A full LIBERO panel is required before deciding whether to start Plus")
    successes = libero.successes["全部"]
    baseline = libero.paired_baseline["全部"]
    return dict(episodes=episodes, successes=successes, baseline_successes=baseline,
                passed=successes > baseline)


def watch(plus_requires_improvement=False):
    if socket.gethostname() != os.environ.get("LIBERO_EVAL_HOST"):
        raise RuntimeError("This evaluation is registered on A100-3")
    OUT.mkdir(exist_ok=True)
    with (OUT / "controller.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panels = []
        status_details = dict(plus_requires_improvement=True) if plus_requires_improvement else {}
        try:
            if not (FINAL / "_CHECKPOINT_METADATA").is_file():
                raise FileNotFoundError(FINAL)
            report("CHECKING_PANELS", panels, **status_details)
            names = ("libero",) if plus_requires_improvement else SOURCES
            for name in names:
                panels.append(load_panel(name))
            run_with_gpus(panels, panels, **status_details)
            if plus_requires_improvement:
                decision = plus_gate(panels[0])
                status_details["plus_gate"] = decision
                if decision["passed"]:
                    report("CHECKING_PLUS_PANEL", panels, **status_details)
                    plus = load_panel("libero_plus")
                    panels.append(plus)
                    run_with_gpus([plus], panels, **status_details)
            report("COMPLETE", panels, **status_details)
        except KeyboardInterrupt:
            for panel in panels:
                panel.refresh()
            report("STOPPED", panels, **status_details)
        except Exception as error:
            report("FAILED", panels, error=str(error), **status_details)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("watch", "worker", "simulator"))
    parser.add_argument("benchmark", choices=SOURCES, nargs="?")
    parser.add_argument("gpu", type=int, nargs="?")
    parser.add_argument("fd", type=int, nargs="?")
    parser.add_argument("--horizon", type=int, choices=(10, 25), default=25)
    parser.add_argument("--execute", type=int, choices=(3, 10, 25), default=25)
    parser.add_argument("--plus-if-libero-improves", action="store_true")
    args = parser.parse_args()
    if args.execute > args.horizon:
        parser.error("execution length cannot exceed prediction length")
    HORIZON = args.horizon
    REPLAN = args.execute
    name = f"exec{REPLAN}" if HORIZON == 25 else f"h{HORIZON}_exec{REPLAN}"
    OUT = HERE / f"eval_{name}_20261221"
    REPORT = HERE.parents[2] / f"log/LIBERO_{name.upper()}_20261221.md"
    if args.role == "watch":
        watch(plus_requires_improvement=args.plus_if_libero_improves)
    elif args.role == "worker":
        worker(args.benchmark, args.gpu)
    else:
        simulator(args.benchmark, args.gpu, args.fd)
