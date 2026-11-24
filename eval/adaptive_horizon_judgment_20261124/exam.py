"""Register, run a leased GPU shard, or summarize the execute25/50 paired judgment."""

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
V = E / "validation"
W = V / HERE.name
MODEL = "expanded_bn"
WEIGHTS = E / "checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000"
NORM = WEIGHTS / "assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json"
R0 = "numpy_seedsequence_42_scene_episode_call_v1"
R1 = "numpy_seedsequence_42_scene_episode_call_replicate_v1"
sys.path.insert(0, str(E / "eval"))
import eae_launch


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(file, scene, length, rep, norm_sha):
    row = read(file)
    expected = dict(scene, execute_steps=length, horizon=50, denoise_steps=10, checkpoint=str(WEIGHTS),
                    step=9000, protocol="clean", model=MODEL, interface="bottleneck", complete=True,
                    norm_stats_sha256=norm_sha, custom_padding_constraint=False, smoothing=False,
                    noise_contract=R1 if rep else R0, official_take_action_recording=True)
    mismatch = {k: (v, row.get(k)) for k, v in expected.items() if row.get(k) != v}
    if mismatch or row.get("replicate", 0) != rep or type(row.get("success")) is not bool:
        raise ValueError(f"Result contract mismatch at {file}: {mismatch}")
    indices = [x["command_index"] for x in row["calls"]]
    if indices != list(range(0, row["steps"], length)) or not 0 < row["steps"] <= row["official_step_limit"]:
        raise ValueError(f"Incorrect native rollout cadence at {file}")
    return dict(success=row["success"], path=str(file), host=row["actual_host"], step_limit=row["official_step_limit"],
                first_noise=row["calls"][0]["noise_sha256"])


def register():
    W.mkdir(parents=True, exist_ok=True)
    with (W / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = W / "MANIFEST.json"
        if path.is_file():
            return read(path)
        main = read(V / "scaleup50_x100_20261112/MANIFEST.json")
        repeat = read(V / "bigdiff_rep1_20261116/MANIFEST.json")
        tasks = repeat["tasks"]
        assert len(set(tasks)) == len(tasks) == 12
        desc = read(next(j["descriptor"] for j in main["jobs"] if j["model"] == MODEL))
        contract = read(desc["historical_contract"])
        assert sha(desc["historical_contract"]) == desc["historical_contract_sha256"]
        norm = sha(NORM)
        cases = {t: [dict(task=t, **s) for s in contract["panels"][t]["scenes"]] for t in tasks}
        for t, scenes in cases.items():
            assert [s["episode"] for s in scenes] == list(range(100)) and len({s["seed"] for s in scenes}) == 100
        entries = []
        for rep, jobs in [(0, main["jobs"]), (1, repeat["jobs"] + repeat["reused"])]:
            for job in jobs:
                t = job["task"]
                if job["model"] == MODEL and t in cases:
                    for row in read(job["summary"])["rows"]:
                        ep = row["episode"]
                        entries.append((t, ep, "r1" if rep else "r0", row["path"], 50, rep))
        old = read(V / "exec25_oldscene_20261111/MANIFEST.json")
        for job in old["jobs"]:
            t = job["task"]
            if job["model"] == MODEL and t in cases:
                for row in read(job["summary"])["rows"]:
                    ep = row["episode"]
                    original = read(row["path"])
                    if all(original.get(k) == v for k, v in cases[t][ep].items()):
                        entries.append((t, ep, "x25", row["path"], 25, 0))

        def audit(entry):
            t, ep, slot, file, length, rep = entry
            return t, ep, slot, validate(file, scene_of(cases[t][ep]), length, rep, norm)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            for t, ep, slot, outcome in pool.map(audit, entries):
                assert slot not in cases[t][ep]
                cases[t][ep][slot] = outcome
        jobs = {}
        for task, scenes in cases.items():
            for s in scenes:
                assert s["r0"]["step_limit"] == s["r1"]["step_limit"]
                assert s["r0"]["first_noise"] != s["r1"]["first_noise"]
                if "x25" in s:
                    assert (s["x25"]["first_noise"], s["x25"]["step_limit"]) == (s["r0"]["first_noise"], s["r0"]["step_limit"])
            for lo in range(0, 100, 20):
                eps = [s["episode"] for s in scenes[lo:lo+20] if "x25" not in s]
                if eps:
                    jobs[f"{task}__{lo:03d}_{lo+19:03d}"] = dict(task=task, episodes=eps)
        manifest = dict(marker="claude-adaptive-horizon-judgment-20261124", model=MODEL, checkpoint=str(WEIGHTS),
                        historical_contract=desc["historical_contract"], historical_contract_sha256=desc["historical_contract_sha256"],
                        noise_contract=desc["noise_contract"], norm_sha256=norm, cases=cases, jobs=jobs)
        eae_launch.atomic(path, manifest)
        return manifest


def result_path(task, ep):
    return W / "results" / "episodes" / task / f"episode{ep:03d}" / "result.json"


def scene_of(case):
    return {k: case[k] for k in ("task", "episode", "seed", "language")}


def current(case, norm):
    if "x25" in case:
        return case["x25"]
    path = result_path(case["task"], case["episode"])
    if not path.is_file():
        return None
    val = validate(path, scene_of(case), 25, 0, norm)
    assert (val["first_noise"], val["step_limit"]) == (case["r0"]["first_noise"], case["r0"]["step_limit"]), path
    return val


def launch(job_id, gpu, manifest):
    spec = manifest["jobs"][job_id]
    root = W / "jobs" / job_id
    root.mkdir(parents=True, exist_ok=True)
    fds = tuple(int(x) for x in os.environ.get("CRAFT_LOCK_FDS", "").split(",") if x)
    if not fds:
        raise RuntimeError("GPU lease descriptors required")
    for fd in fds:
        os.fstat(fd)
    with (root / "job.lock").open("a") as lock, contextlib.ExitStack() as files:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "DONE.json").is_file():
            return
        runtime = root / f"attempt-{time.time_ns()}"
        runtime.mkdir()
        job = dict(spec, model=MODEL, checkpoint=str(WEIGHTS), checkpoint_step=9000, total_optimizer_updates=10000,
                   interface="bottleneck", out=str(W / "results"), historical_contract=manifest["historical_contract"],
                   historical_contract_sha256=manifest["historical_contract_sha256"], noise_contract=manifest["noise_contract"],
                   execute_steps=25, denoise_steps=10, horizon=50)
        descriptor = root / "descriptor.json"
        if descriptor.exists():
            assert read(descriptor) == job
        else:
            eae_launch.atomic(descriptor, job)
        with socket.socket() as port_selector:
            port_selector.bind(("127.0.0.1", 0))
            port = port_selector.getsockname()[1]
        job.update(host=socket.gethostname(), runtime=str(runtime), port=port, immutable_descriptor_sha256=sha(descriptor))
        payload = runtime / "JOB.json"
        eae_launch.atomic(payload, job)
        eae_launch.atomic(runtime / "official_registration.json", dict(checkpoint=str(WEIGHTS), step=9000,
                          norm_stats_sha256=manifest["norm_sha256"], descriptor_sha256=sha(descriptor)))
        eae_launch.atomic(runtime / "official_launcher_ready.json", dict(ready=True, marker=manifest["marker"],
                          source_contract=manifest["historical_contract_sha256"]))
        env = dict(eae_launch.clean_environment(), FORE_EXEC25_JOB=str(payload))
        senv = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        sim_env = eae_launch.sim_environment(env, gpu)
        children = []

        def child(role, python, args, child_env):
            log = files.enter_context((runtime / (role + ".log")).open("a"))
            proc = subprocess.Popen([str(python), "-Bu", str(HERE / "native.py"), role, *args],
                        cwd=E, env=child_env, stdout=log, stderr=subprocess.STDOUT, pass_fds=fds)
            children.append(proc)
            return proc

        def stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            ready = runtime / "server_ready.json"
            server = child("serve", eae_launch.JAX, ["--checkpoint", str(WEIGHTS), "--port", str(port), "--ready", str(ready)], senv)
            deadline = time.monotonic() + 3600
            while not ready.exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Server did not start; see {runtime}/serve.log")
                time.sleep(2)
            worker = child("worker", eae_launch.SIM, ["--stage", "all", "--shard", "0", "--port", str(port)], sim_env)
            while worker.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited during simulation; see {runtime}")
                time.sleep(4)
            if worker.returncode:
                raise RuntimeError(f"Worker failed {worker.returncode}; see {runtime}/worker.log")
            for ep in spec["episodes"]:
                assert current(manifest["cases"][spec["task"]][ep], manifest["norm_sha256"])
            eae_launch.atomic(root / "DONE.json", dict(complete=True, job_id=job_id, episodes=spec["episodes"], host=job["host"]))
        finally:
            for proc in reversed(children):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def paired(diffs):
    if not diffs:
        return None
    rng = random.Random(20261124)
    n = len(diffs)
    draws = sorted(100 * sum(rng.choices(diffs, k=n))/n for _ in range(4000))
    return dict(n=n, delta_pp=100 * sum(diffs)/n, ci95=[draws[99], draws[3899]],
                wins=diffs.count(1), losses=diffs.count(-1))


def report(manifest):
    rows = []
    for task, cases in manifest["cases"].items():
        selected = [(c, current(c, manifest["norm_sha256"])) for c in cases]
        valid = [(c, r) for c, r in selected if r is not None]
        length = paired([int(r["success"]) - int(c["r0"]["success"]) for c, r in valid])
        noise = paired([int(c["r0"]["success"]) - int(c["r1"]["success"]) for c in cases])
        rows.append(dict(task=task, n=len(valid), expected=100, acc25=sum(r["success"] for _, r in valid),
                         acc50_r0=sum(c["r0"]["success"] for c in cases), acc50_r1=sum(c["r1"]["success"] for c in cases),
                         n50=len(cases), d_len=length, d_noise=noise,
                         significantly_prefers_50=(length["ci95"][1] < 0 if len(valid) == 100 else None)))
    total = sum(r["n"] for r in rows)
    done = total == 1200 and len(rows) == 12
    negative = [r["task"] for r in rows if r["significantly_prefers_50"]]
    conclusion = None if not done else ("显著偏好固定50步的任务为" + "、".join(negative) + "。" if negative else
                                         "12项任务均未显示固定25步显著较差，按预设判据结束自适应执行长度路线。")
    result = dict(complete=done, status="COMPLETE" if done else "RUNNING", episodes=total, expected=1200,
                  rows=rows, conclusion=conclusion, bootstrap="paired scene percentile, 4000 draws, seed 20261124",
                  reused=sum("x25" in s for cases in manifest["cases"].values() for s in cases), updated_at=time.time())
    eae_launch.atomic(W / "REPORT.json", result)
    lines = ["# 扩大双路固定执行长度判定", "", f"执行 25 步已完成 {total}/1200 场，其中复用历史同场景 {result['reused']} 场。差值单位为百分点，区间为逐任务场景配对 bootstrap 95% 区间。", "",
             "| 任务 | 25步 r0 | 50步 r0 | 50步 r1 | 25−50 r0 [95% CI] | 50 r0−r1 [95% CI] | 显著偏好50步 |",
             "|---|---:|---:|---:|---:|---:|---|"]

    def delta(d):
        if d is None:
            return "—"
        lo, hi = d["ci95"]
        return f"{d['delta_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    for r in rows:
        verdict = {None: "待齐", False: "否", True: "是"}[r["significantly_prefers_50"]]
        episodes25 = f"{r['acc25']}/{r['n']}" if r["n"] else "待出"
        lines.append(f"| {r['task']} | {episodes25} | {r['acc50_r0']}/100 | {r['acc50_r1']}/100 | "
                     f"{delta(r['d_len'])} | {delta(r['d_noise'])} | {verdict} |")
    if conclusion:
        lines.extend(("", conclusion))
    draft = W / f"REPORT.md.{os.getpid()}.tmp"
    draft.write_text("\n".join(lines) + "\n")
    draft.replace(W / "REPORT.md")
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("jobs")
    sub.add_parser("report")
    run = sub.add_parser("run")
    run.add_argument("job_id")
    run.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    manifest = register()
    if args.cmd == "jobs":
        print(json.dumps([j for j in manifest["jobs"] if not (W / "jobs" / j / "DONE.json").exists()]))
    elif args.cmd == "report":
        print(json.dumps(report(manifest), ensure_ascii=False))
    else:
        launch(args.job_id, args.gpu, manifest)


if __name__ == "__main__":
    main()
