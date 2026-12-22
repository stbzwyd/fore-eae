"""Finish the other 38 CORD tasks with the registered native execute25 runner."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
VALIDATION = E / "validation"
OUT = VALIDATION / HERE.name
PREVIOUS = VALIDATION / "adaptive_horizon_judgment_20261124"
FINAL_DOC = E.parents[2] / "log/CORD_EXEC25_FULL50_20261219.md"
runner_path = E / "eval/adaptive_horizon_judgment_20261124/exam.py"
runner_spec = importlib.util.spec_from_file_location("registered_exec25_runner", runner_path)
native = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(native)

native.W = OUT
read = native.read
atomic = native.eae_launch.atomic


def inspect_original(jobs, scenes, norm):
    outcomes = {}
    for job in jobs:
        for record in read(job["summary"])["rows"]:
            episode = record["episode"]
            result = native.validate(record["path"], scenes[episode], 50, 0, norm)
            if episode in outcomes or result["success"] != record["success"]:
                raise ValueError(f"R0 reference mismatch in {record['path']}")
            outcomes[episode] = result
    if set(outcomes) != set(range(100)):
        raise ValueError(f"Incomplete historical reference for {jobs[0]['task']}")
    return jobs[0]["task"], outcomes


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = OUT / "MANIFEST.json"
        if path.exists():
            return read(path)
        parent = read(PREVIOUS / "MANIFEST.json")
        existing = read(PREVIOUS / "REPORT.json")
        assert existing["complete"] and existing["episodes"] == existing["expected"] == 1200
        reference = VALIDATION / "scaleup50_x100_20261112/MANIFEST.json"
        main = read(reference)
        model_jobs = defaultdict(list)
        for row in main["jobs"]:
            if row["model"] == native.MODEL:
                model_jobs[row["task"]].append(row)
        assert len(model_jobs) == 50
        prior_rows = {row["task"]: row for row in existing["rows"]}
        assert set(prior_rows) == set(parent["cases"]) and len(prior_rows) == 12
        assert set(prior_rows) < set(model_jobs)
        assert all(row["n"] == row["n50"] == 100 for row in prior_rows.values())
        assert sum(row["acc25"] for row in prior_rows.values()) == 911
        assert sum(row["acc50_r0"] for row in prior_rows.values()) == 721
        norm = native.sha(native.NORM)
        assert norm == parent["norm_sha256"] and str(native.WEIGHTS) == parent["checkpoint"]
        contract_path = parent["historical_contract"]
        assert native.sha(contract_path) == parent["historical_contract_sha256"]
        contract = read(contract_path)
        cases = {
            t: [dict(task=t, **s) for s in contract["panels"][t]["scenes"]]
            for t in sorted(set(model_jobs) - set(prior_rows))
        }
        assert len(cases) == 38
        for scenes in cases.values():
            assert [s["episode"] for s in scenes] == list(range(100))
            assert len({s["seed"] for s in scenes}) == 100
        with ThreadPoolExecutor(max_workers=12) as pool:
            checked = pool.map(lambda task: inspect_original(model_jobs[task], cases[task], norm), cases)
            for task, outcomes in checked:
                for ep, outcome in outcomes.items():
                    cases[task][ep]["r0"] = outcome
        old = read(VALIDATION / "exec25_oldscene_20261111/MANIFEST.json")
        for job in old["jobs"]:
            if job["model"] != native.MODEL or job["task"] not in cases:
                continue
            for record in read(job["summary"])["rows"]:
                scene = cases[job["task"]][record["episode"]]
                record_result = read(record["path"])
                if not all(record_result.get(k) == v for k, v in native.scene_of(scene).items()):
                    continue
                result = native.validate(record["path"], native.scene_of(scene), 25, 0, norm)
                assert result["step_limit"] == scene["r0"]["step_limit"]
                assert result["first_noise"] == scene["r0"]["first_noise"]
                scene["x25"] = result
        jobs = {}
        for task, scenes in cases.items():
            for start in range(0, 100, 20):
                eps = [s["episode"] for s in scenes[start:start + 20] if "x25" not in s]
                if eps:
                    jobs[f"{task}__{start:03d}_{start + 19:03d}"] = dict(task=task, episodes=eps)
        reused = sum("x25" in s for scenes in cases.values() for s in scenes)
        assert reused + sum(len(s["episodes"]) for s in jobs.values()) == 3800
        assert 721 + sum(s["r0"]["success"] for scenes in cases.values() for s in scenes) == 3337
        manifest = dict(
            marker=HERE.name, model=native.MODEL, checkpoint=str(native.WEIGHTS),
            historical_contract=contract_path, historical_contract_sha256=parent["historical_contract_sha256"],
            noise_contract=parent["noise_contract"], norm_sha256=norm, cases=cases, jobs=jobs,
            previous_rows=prior_rows, previous_report=str(PREVIOUS / "REPORT.json"),
            target_total=5000, new_target=3800, reused_new_tasks=reused,
        )
        atomic(path, manifest)
        return manifest


def file_status(case):
    return "x25" in case or native.result_path(case["task"], case["episode"]).is_file()


def status(manifest):
    cases = manifest["cases"]
    return dict(
        reference_tasks=12,
        extra_complete_tasks=sum(all(file_status(c) for c in group) for group in cases.values()),
        extra_completed=sum(file_status(c) for group in cases.values() for c in group),
        extra_target=3800, eligible_reuse=manifest["reused_new_tasks"],
        dispatched_shards=len(manifest["jobs"]),
        finished_shards=sum((OUT / "jobs" / key / "DONE.json").is_file() for key in manifest["jobs"]),
    )


def report(manifest):
    previous = read(manifest["previous_report"])
    assert {r["task"]: r for r in previous["rows"]} == manifest["previous_rows"]
    norms = manifest["norm_sha256"]
    rows = {task: dict(n=100, acc25=r["acc25"], acc50=r["acc50_r0"], paired50=r["acc50_r0"],
                       wins=r["d_len"]["wins"], losses=r["d_len"]["losses"], source="previous_12")
            for task, r in manifest["previous_rows"].items()}

    def summarize_task(item):
        task, scenes = item
        found = [(c, native.current(c, norms)) for c in scenes]
        valid = [(c, v) for c, v in found if v is not None]
        delta = Counter(int(v["success"]) - int(c["r0"]["success"]) for c, v in valid)
        return task, dict(n=len(valid), acc25=sum(v["success"] for _, v in valid),
                          acc50=sum(c["r0"]["success"] for c in scenes),
                          paired50=sum(c["r0"]["success"] for c, _ in valid),
                          wins=delta[1], losses=delta[-1], source="additional_38")

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows.update(pool.map(summarize_task, manifest["cases"].items()))
    completed = sum(r["n"] for r in rows.values())
    acc25 = sum(r["acc25"] for r in rows.values())
    paired50 = sum(r["paired50"] for r in rows.values())
    assert sum(r["acc50"] for r in rows.values()) == 3337
    assert sum(r["wins"] - r["losses"] for r in rows.values()) == acc25 - paired50
    done = completed == 5000 and len(rows) == 50 and all(r["n"] == 100 for r in rows.values())
    result = dict(complete=done, status="COMPLETE" if done else "RUNNING",
                  episodes=completed, expected=5000, paired_25=acc25, paired_50=paired50,
                  historical_50=3337, paired_delta_pp=100 * (acc25 - paired50) / completed,
                  updated_at=time.time(), rows=rows, **status(manifest))
    updated = datetime.fromtimestamp(result["updated_at"], ZoneInfo("Asia/Shanghai"))
    lines = [
        "# CORD 执行 25 步与 50 步对照",
        "",
        f"北京时间 {updated:%Y-%m-%d %H:%M}。状态为{'已完成' if done else '评测中'}。",
        "",
        "RoboTwin 2.0 clean。两组使用同一 CORD 检查点、场景、指令和 r0 噪声。每次预测 50 步动作，分别执行 25 或 50 步后重规划。",
        "",
        f"已核对 {completed:,} / 5,000 场。旧 12 项复用 1,200 场，新 38 项已计入 {completed - 1200:,} / 3,800 场。",
        "",
    ]
    if done:
        lines.extend([
            f"**全 50 任务平均**为 25 步 **{acc25}/5,000（{100 * acc25 / completed:.2f}%）**，"
            f"50 步 **{paired50}/5,000（{100 * paired50 / completed:.2f}%）**，"
            f"差值 **{result['paired_delta_pp']:+.2f} 个百分点**。",
            "",
        ])
    else:
        lines.extend([
            "50 步全 50 任务基准为 **3,337/5,000（66.74%）**。25 步全 50 项平均会在 5,000 场齐全后显示。",
            "",
        ])
    lines.extend([
        "| 任务 | 已完成 | 25 步成功率 | 同场景 50 步成功率 | 25 步 − 50 步（百分点） | 25 步胜 / 负 | 来源 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for task, row in sorted(rows.items()):
        source = "旧 12 项" if row["source"] == "previous_12" else "本次补齐"
        n = row["n"]
        if n:
            rates = [f"{100 * row[key] / n:.1f}%（{row[key]}/{n}）" for key in ("acc25", "paired50")]
            difference = f"{100 * (row['acc25'] - row['paired50']) / n:+.1f}"
            flips = f"{row['wins']} / {row['losses']}"
        else:
            rates, difference, flips = ["—", "—"], "—", "—"
        lines.append(f"| `{task}` | {n}/100 | {rates[0]} | {rates[1]} | {difference} | {flips} | {source} |")
    if done:
        lines.append(f"| **全 50 项平均** | **5,000/5,000** | **{100 * acc25 / completed:.2f}%** | "
                     f"**{100 * paired50 / completed:.2f}%** | **{result['paired_delta_pp']:+.2f}** | "
                     f"{sum(r['wins'] for r in rows.values())} / {sum(r['losses'] for r in rows.values())} | — |")
    destinations = [OUT / "REPORT.md"]
    if done:
        destinations.append(FINAL_DOC)
    for destination in destinations:
        draft = destination.with_suffix(f".{time.time_ns()}.tmp")
        draft.write_text("\n".join(lines) + "\n")
        draft.replace(destination)
    atomic(OUT / "REPORT.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for m in ("register", "status", "report", "jobs"):
        sub.add_parser(m)
    run = sub.add_parser("run")
    run.add_argument("job")
    run.add_argument("--gpu", required=True, type=int)
    a = p.parse_args()
    manifest = register()
    if a.mode == "jobs":
        print(json.dumps(list(manifest["jobs"])))
    elif a.mode == "run":
        native.launch(a.job, a.gpu, manifest)
    elif a.mode == "report":
        with (OUT / "snapshot.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = report(manifest)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False))
    else:
        print(json.dumps(status(manifest), ensure_ascii=False))


if __name__ == "__main__":
    main()
