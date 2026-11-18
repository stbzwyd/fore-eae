"""Publish paired semantic-gate results, preserving the frozen legacy metric meanings."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
import random
from statistics import mean

from suite import (BLOCKS, CONDITIONS, E, MODELS, OUT, PANEL, TASKS, HERE, atomic, cells,
                   completed, directory, legacy_directory, now, read, scenes, sha, taskcmd_reference)

LEGACY = "reorder_contact_v2"
LABELS = {"B0":"B0", "expanded_plain":"扩大普通", "expanded_bn":"扩大双路"}
REPS = 5000


def value(row, metric):
    if metric == "official":
        return int(row["success"])
    sem = row["semantic"]
    if metric == "first_grasp":
        return int(bool((sem.get("first_grasp") or {}).get("compliant")))
    if metric == "default_ever":
        return int(sem["default_ever"])
    if metric in ("changed_success", "default_success"):
        return int(sem[metric.replace("_success", "_sequence_success")])
    raise ValueError(metric)


def paired(differences):
    if not differences:
        return dict(n=0, delta_pp=None, ci95_pp=None)
    rng = random.Random(20261118)
    n = len(differences)
    if len(set(differences)) == 1:
        bounds = [100*differences[0]]*2
    else:
        samples = sorted(100*sum(rng.choices(differences,k=n))/n for _ in range(REPS))
        bounds = [samples[int(REPS*.025)],samples[int(REPS*.975)-1]]
    return dict(n=n,delta_pp=100*mean(differences),ci95_pp=bounds)


def load_cell(condition, model, task):
    if condition == LEGACY:
        return completed(legacy_directory("reorder",model,task),task), 0
    new = completed(directory(condition,model,task),task)
    old = taskcmd_reference(model,task) if condition == "taskcmd" else {}
    if new.keys() & old.keys():
        raise ValueError(f"Duplicate trials in taskcmd reference and resumed run: {model}/{task}")
    plan = {s["episode"]:s for s in scenes(condition,task)}
    for ep, r in new.items():
        if (r["seed"], r["model"], r["condition"], r["replicate"], r["checkpoint"]) != (
                plan[ep]["seed"],model,condition,0,PANEL["models"][model]["checkpoint"]):
            raise ValueError(f"Wrong run identity for {condition}/{model}/{task}/{ep}")
    return old | new, len(old)


def failure_verb(row):
    step = row["blocked_step"]
    if step is None:
        return "走完步骤后任务失败"
    return "+".join(sorted(set(f["verb"] for f in step["frames"])))


def summarize(condition,model,task,data,reference_count):
    r = dict(condition=condition,model=model,task=task,completed=len(data),planned=50,
             reused_reference=reference_count,episodes=sorted(data))
    metrics = ("first_grasp",) if condition == LEGACY else (
        ("official","first_grasp","changed_success","default_success","default_ever") if condition == "reorder" else ("official",))
    r.update({key:sum(value(x,key) for x in data.values()) for key in metrics})
    if condition == "reorder":
        r["grasp_compliant"] = sum(g["compliant"] for x in data.values() for g in x["semantic"]["grasp_events"])
        r["planned_grasp_events"] = sum(x["semantic"]["planned_grasp_events"] for x in data.values())
    if condition in ("goalstep","reorder"):
        primary = "changed_success" if condition == "reorder" else "official"
        r["failure_verbs"] = dict(Counter(failure_verb(x) for x in data.values() if not value(x,primary)))
    return r


def summary():
    raw, rows, comparisons, interactions = {}, [], [], []
    for condition in (LEGACY,*CONDITIONS):
        these = cells("reorder" if condition == LEGACY else condition)
        for _,model,task in these:
            data, reused = load_cell(condition,model,task)
            raw[condition,model,task] = data
            rows.append(summarize(condition,model,task,data,reused))
        for task in dict.fromkeys(t for _,_,t in these):
            p,b = (raw[condition,m,task] for m in MODELS[1:])
            common = sorted(p.keys() & b.keys())
            if any(p[i]["seed"] != b[i]["seed"] for i in common):
                raise ValueError(f"Unpaired seeds for {condition}/{task}")
            metrics = {"reorder":("official","changed_success","default_success","first_grasp","default_ever"),
                       LEGACY:("first_grasp",)}.get(condition,("official",))
            for metric in metrics:
                diff = [value(b[i],metric)-value(p[i],metric) for i in common]
                comparisons.append(dict(condition=condition,task=task,metric=metric,
                                        episodes=common,**paired(diff)))
    for task in TASKS:
        groups = [raw[c,m,task] for c in ("goalstep","taskcmd") for m in ("expanded_bn","expanded_plain")]
        common = sorted(set.intersection(*(set(g) for g in groups)))
        for i in common:
            assert len({g[i]["seed"] for g in groups})==1
        diff = [value(groups[0][i],"official")-value(groups[1][i],"official")
                -value(groups[2][i],"official")+value(groups[3][i],"official") for i in common]
        interactions.append(dict(task=task,episodes=common,**paired(diff)))
    common_totals = {}
    for condition, metric in [(LEGACY,"first_grasp"),("reorder","changed_success")]:
        counts = dict.fromkeys(MODELS,0)
        total = 0
        for task in BLOCKS:
            groups = [raw[condition,m,task] for m in MODELS]
            ids = set.intersection(*(set(g) for g in groups))
            total += len(ids)
            for model,group in zip(MODELS,groups):
                for ep in ids:
                    assert len({g[ep]["seed"] for g in groups}) == 1
                    counts[model] += value(group[ep],metric)
        common_totals[condition] = dict(n=total, successes=counts, metric=metric)
    offline = read(OUT/"OFFLINE_REPORT.json")
    diagnostics = optional_compound_stalls(raw)
    return dict(**diagnostics, utc=now(), planned_per_cell=50, rows=rows,comparisons=comparisons,common_totals=common_totals,
                interaction_goalstep_minus_taskcmd=interactions, bootstrap=dict(unit="matched scene",draws=REPS,seed=20261118),
                legacy_validity={"first_grasp":"formal", "changed_success":"旧切换器，无效",
                                 "stepcmd500":"绝对位姿切换器，原始500场仅作离线核对"},
                expert=read(OUT/"EXPERT_ACCEPTANCE.json"),
                offline={k:offline[k] for k in ("utc","status","available","terminal_by_cell") if k in offline})


def compound_stalls(raw):
    # Load just the terminal compound steps; immutable per-episode measurements are cached.
    candidates = {}
    for (condition, model, task), trials in raw.items():
        if condition not in ("reorder", "goalstep"):
            continue
        metric = "changed_success" if condition == "reorder" else "official"
        for ep, row in trials.items():
            blocked = row["blocked_step"]
            if value(row, metric) or not blocked or len(blocked["frames"]) < 2:
                continue
            folder = directory(condition, model, task) / "episodes" / task / f"episode{ep:03d}"
            candidates[str(folder)] = dict(finished_utc=row["finished_utc"], condition=condition,
                                           model=model, task=task, episode=ep)
    cache_path = OUT / "COMPOUND_STALL_DETAILS.json"
    previous = read(cache_path)
    code_files = [HERE / "compound_stalls.py", HERE / "semantic_monitor.py"]
    version = [sha(p) for p in code_files]
    cached = previous.get("episodes", {}) if previous.get("version") == version else {}
    missing = [path for path, row in candidates.items()
               if cached.get(path, {}).get("finished_utc") != row["finished_utc"] or "error" in cached[path]]
    if missing:
        sys.path.insert(0, str(E / "eval"))
        import eae_launch
        result = subprocess.run([str(eae_launch.SIM), "-B", str(code_files[0])],
                                input=json.dumps(missing), text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Terminal step trace analysis failed: {result.stderr}")
        for path, detail in json.loads(result.stdout).items():
            cached[path] = dict(**candidates[path], **detail)
        atomic(cache_path, dict(version=version, episodes=cached))
    groups = {}
    for path, row in candidates.items():
        group = row["condition"], row["model"], row["task"]
        counts = groups.setdefault(group, {"outcomes":Counter(), "retreat":Counter(), "errors":[]})
        detail = cached[path]
        counts["outcomes"][detail["outcome"]] += 1
        if "error" in detail:
            counts["errors"].append(dict(episode=row["episode"], error=detail["error"]))
        for retreat in detail["retreat"].values():
            counts["retreat"][retreat] += 1
    return [dict(condition=c, model=m, task=t, **counts) for (c,m,t), counts in groups.items()]


def optional_compound_stalls(raw):
    # The live dispatcher refreshes this report. Optional archive diagnostics
    # must not prevent it from saving the pre-registered scores or issuing work.
    try:
        return dict(compound_stalls=compound_stalls(raw), compound_stall_error=None)
    except Exception as exc:
        return dict(compound_stalls=[], compound_stall_error=f"{type(exc).__name__}: {exc}")


def rate(row, name, denom="completed"):
    return f"{row[name]}/{row[denom]}" if row[denom] else "—"


def table(rows, header):
    return ["| "+" | ".join(header)+" |","|"+"|".join(["---"]*len(header))+"|",
            *["| "+" | ".join(str(x) for x in row)+" |" for row in rows],""]


def write_markdown(report):
    rows=report["rows"]
    lines=table([(r["task"],LABELS[r["model"]],rate(r,"first_grasp"),f"{r['completed']}/50","旧切换器，无效")
                 for r in rows if r["condition"]==LEGACY],
                ["旧改序·接触修复批","模型","首次抓对／已完成","进度","changed_success"])
    stamp=datetime.fromisoformat(report["utc"]).astimezone(timezone(timedelta(hours=8)))
    lines += [f"北京时间 {stamp:%Y-%m-%d %H:%M}。首次抓对要求指定手和物体同时正确，分母为所有已完成的场景。","",
              "### 语义切换器下的模型表现",""]
    lines += table([(r["task"],LABELS[r["model"]],rate(r,"official"),rate(r,"first_grasp"),rate(r,"changed_success"),
                     rate(r,"default_success"),rate(r,"default_ever"),rate(r,"grasp_compliant","planned_grasp_events"),f"{r['completed']}/50")
                    for r in rows if r["condition"]=="reorder"],
                   ["改序任务","模型","官方成功","first_grasp","changed_success","default_success（终态）","default_ever（曾做到）","逐步抓对／计划抓取","进度"])
    lines += ["RGB 改序原批次的后两条摆放命令只说「放在旁边」，终局按蓝、绿、红从左到右判分。首抓单列；终局分数包含对未明说摆放方向的推断。方向明确版使用独立批次。",""]
    lines += table([(r["condition"],r["task"],LABELS[r["model"]],rate(r,"official"),f"{r['completed']}/50",r["reused_reference"])
                    for r in rows if r["condition"] in ("taskcmd","goalstep")],
                   ["指令条件","任务","模型","官方成功／已完成","进度","复用原 taskcmd 场次"])
    comp_rows=[]
    for c in [*report["comparisons"], *(dict(i,condition="goalstep−taskcmd",metric="交互项") for i in report["interaction_goalstep_minus_taskcmd"])]:
        if not c["n"]:
            continue
        lo,hi=c["ci95_pp"]
        comp_rows.append([c["condition"],c["task"],c["metric"],c["n"],f"{c['delta_pp']:+.1f}",f"[{lo:+.1f}, {hi:+.1f}]"])
    lines += ["### 双路减普通，同场景配对",""]
    lines += table(comp_rows,["条件","任务","指标","共同场景","配对差 pp","场景 bootstrap 95% CI，pp"])
    lines += ["### 失败场次最后停留的动词",""]
    failrows=[(r["condition"],r["task"],LABELS[r["model"]],sum(r["failure_verbs"].values()),
               "，".join(f"{v} {n}" for v,n in sorted(r["failure_verbs"].items())) or "—")
              for r in rows if "failure_verbs" in r and r["completed"]]
    lines += table(failrows,["条件","任务","模型","失败场次","终点动词（同一步的动词合并）"])
    if report["compound_stall_error"]:
        lines += ["逐动作复核暂不可用；本次正式成功数已按逐场回执汇总。",
                  report["compound_stall_error"], ""]
    if report["compound_stalls"]:
        lines += ["复合步骤逐动作复核。每场在卡住的整步内逐动作检查两只手；退回项分别统计发出开爪指令且末端实际抬高 4 cm，以及仅靠 30 动作超时放行。",""]
        for group in report["compound_stalls"]:
            outcomes = "；".join(f"{label} {n} 场" for label,n in sorted(group["outcomes"].items()))
            retreat = "；".join(f"{label} {n} 场" for label,n in sorted(group["retreat"].items()))
            lines += [f'- {group["condition"]} / {group["task"]} / {LABELS[group["model"]]}：{outcomes}。'
                      + (f"退回判定：{retreat}。" if retreat else "")]
            for issue in group["errors"]:
                lines.append(f'  - 场景 {issue["episode"]} 的复核异常：{issue["error"]}')
        lines += [""]
    lines += ["改序按改后序列成功统计失败。taskcmd 全程使用固定指令，停步动词为 n/a。","",
              "### 专家验收和旧轨迹复判",""]
    exp=report["expert"]
    lines += table([(t,x["passed"],x["attempted"],x["required"]) for t,x in exp.get("counts",{}).items()],
                   ["任务","全部步骤及官方成功","已回放","要求"])
    failure=exp.get("first_failure") or {}
    if failure:
        step=failure.get("blocked_step") or {}
        lines += [f"专家停止于 {failure.get('task')} 场景 {failure.get('episode')}。"
                  f"步骤索引 {step.get('index','—')}，命令 {step.get('caption','—')}。",""]
        if failure.get("technical_error"):
            lines += [failure["technical_error"].strip().splitlines()[-1],""]
    offline=report["offline"]
    columns=("source","task","model","scenes","true","false","unknown","no_observed_terminal_stall")
    lines += table([tuple(r.get(k,0) for k in columns) for r in offline.get("terminal_by_cell",[])],
                   ["旧批","任务","模型","轨迹","旧末步卡住、新谓词真","旧末步卡住、新谓词假","测量缺失","无停留末步"])
    lines += ["每场全部步骤的提前满足次数见 [离线复判](../validation/semantic_step_gate_20261118/OFFLINE_REPORT.md)。",""]
    lines += ["### 当前读数",""]
    for control, label in [(LEGACY,"旧改序首抓正确"),("reorder","语义切换器改序成功")]:
        totals=report["common_totals"][control]
        if totals["n"]:
            parts=[f"{LABELS[m]} {totals['successes'][m]}/{totals['n']}" for m in MODELS]
            lines += [label+"，积木两任务三模型共同场景为"+"、".join(parts)+"。",""]
    dest=E/"docs/SEMANTIC_STEP_GATE_20261118.md"
    tmp=dest.with_name(dest.name+f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines),encoding="utf-8")
    tmp.replace(dest)


def collect():
    report=summary()
    atomic(OUT/"REPORT.json",report)
    write_markdown(report)
    from record_acceptance import record_finished
    record_finished(report)
    return report


if __name__=="__main__":
    report=collect()
    print(report["utc"], len(report["rows"]), "cells")
