"""Publish paired semantic-gate results, preserving the frozen legacy metric meanings."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
import random
from statistics import mean

from rgb_order import RGB, DIRECTIONAL
from suite import (BLOCKS, E, MODELS, OUT, PANEL, TASKS, HERE, atomic, cells,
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
    archive = (condition == LEGACY or
               condition == "reorder" and (model == "B0" or task == RGB))
    r["use"] = ("旧接触批，仅首抓" if condition == LEGACY else
                "原 RGB 措辞有歧义，仅首抓" if condition == "reorder" and task == RGB else
                "B0 已冻结，仅首抓" if archive else "正式")
    reorder = condition in ("reorder", DIRECTIONAL)
    metrics = (("first_grasp",) if archive else
               ("official","first_grasp","changed_success","default_success","default_ever") if reorder else ("official",))
    r.update({key:sum(value(x,key) for x in data.values()) for key in metrics})
    if reorder and not archive:
        r["grasp_compliant"] = sum(g["compliant"] for x in data.values() for g in x["semantic"]["grasp_events"])
        r["planned_grasp_events"] = sum(x["semantic"]["planned_grasp_events"] for x in data.values())
    if (reorder or condition == "goalstep") and not archive:
        primary = "changed_success" if reorder else "official"
        r["failure_verbs"] = dict(Counter(failure_verb(x) for x in data.values() if not value(x,primary)))
    return r


def summary():
    raw, rows, comparisons, interactions = {}, [], [], []
    for condition in (LEGACY,"reorder",DIRECTIONAL,"goalstep","taskcmd"):
        these = cells("reorder" if condition == LEGACY else condition)
        if condition == DIRECTIONAL:
            these = [(condition, model, RGB) for model in MODELS[1:]]
        for _,model,task in these:
            data, reused = load_cell(condition,model,task)
            raw[condition,model,task] = data
            rows.append(summarize(condition,model,task,data,reused))
        for task in dict.fromkeys(t for _,_,t in these):
            p,b = (raw[condition,m,task] for m in MODELS[1:])
            common = sorted(p.keys() & b.keys())
            if any(p[i]["seed"] != b[i]["seed"] for i in common):
                raise ValueError(f"Unpaired seeds for {condition}/{task}")
            metrics = (("first_grasp",) if condition == LEGACY or condition == "reorder" and task == RGB
                       else ("official","changed_success","default_success","first_grasp","default_ever")
                       if condition in ("reorder",DIRECTIONAL) else ("official",))
            for metric in metrics:
                diff = [value(b[i],metric)-value(p[i],metric) for i in common]
                comparisons.append(dict(condition=condition,task=task,metric=metric,
                                        episodes=common,**paired(diff)))
    for task in TASKS:
        groups = [raw[c,m,task] for c in ("goalstep","taskcmd") for m in ("expanded_bn","expanded_plain")]
        common = sorted(set.intersection(*(set(g) for g in groups)))
        for i in common:
            assert len({g[i]["seed"] for g in groups})==1
        gaps = [[value(b[i],"official")-value(p[i],"official") for i in common]
                for b,p in (groups[:2],groups[2:])]
        counts = [sum(value(group[i],"official") for i in common) for group in groups]
        diff = [goal-taskcmd for goal,taskcmd in zip(*gaps)]
        interactions.append(dict(task=task, episodes=common, goalstep=paired(gaps[0]), taskcmd=paired(gaps[1]),
                                 counts=dict(zip(("goal_bn","goal_plain","task_bn","task_plain"),counts)), **paired(diff)))
    common_totals = {}
    for key, metric, models in [(LEGACY,"first_grasp",MODELS),("semantic_cf_reorder","changed_success",MODELS[1:])]:
        counts = dict.fromkeys(models,0)
        total = 0
        for task in BLOCKS:
            condition = LEGACY if key == LEGACY else DIRECTIONAL if task == RGB else "reorder"
            groups = [raw[condition,m,task] for m in models]
            ids = set.intersection(*(set(g) for g in groups))
            total += len(ids)
            for ep in ids:
                assert len({g[ep]["seed"] for g in groups}) == 1
                for model,group in zip(models,groups):
                    counts[model] += value(group[ep],metric)
        common_totals[key] = dict(n=total, successes=counts, metric=metric)
    offline = read(OUT/"OFFLINE_REPORT.json")
    diagnostics = optional_compound_stalls(raw)
    return dict(**diagnostics, green_geometry=paired_geometry_status(raw), utc=now(), planned_per_cell=50, rows=rows,comparisons=comparisons,common_totals=common_totals,
                interaction_goalstep_minus_taskcmd=interactions, bootstrap=dict(unit="matched scene",draws=REPS,seed=20261118),
                legacy_validity={"first_grasp":"formal", "changed_success":"旧切换器，无效",
                                 "stepcmd500":"绝对位姿切换器，原始500场仅作离线核对"},
                expert=read(OUT/"EXPERT_ACCEPTANCE.json"),
                bell_expert=read(OUT/"BELL_EXPERT_ACCEPTANCE.json"),
                prompt_tokens=read(OUT/"PROMPT_TOKENS_FIRST3.json"),
                offline={k:offline[k] for k in ("utc","status","available","terminal_by_cell") if k in offline})


def paired_geometry_status(raw):
    task = "stack_blocks_three"
    counts = {m:len(raw["reorder",m,task]) for m in MODELS[1:]}
    path = OUT / "STACK_GEOMETRY_PAIRED30.json"
    if path.exists():
        return read(path)
    if min(counts.values()) < 30:
        return dict(status="waiting", counts=counts)
    try:
        sys.path.insert(0,str(E/"eval"))
        import eae_launch
        subprocess.run([str(eae_launch.SIM), "-B", str(HERE/"paired_stack.py")],
                             capture_output=True, text=True, check=True)
        return read(path)
    except (OSError, subprocess.CalledProcessError) as exc:
        return dict(status="error",counts=counts,error=(getattr(exc,"stderr",None) or str(exc))[-1500:])


def compound_stalls(raw):
    # Load just the terminal compound steps; immutable per-episode measurements are cached.
    candidates = {}
    for (condition, model, task), trials in raw.items():
        if (model == "B0" or condition not in ("reorder", DIRECTIONAL, "goalstep")
                or condition == "reorder" and task == RGB):
            continue
        metric = "official" if condition == "goalstep" else "changed_success"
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
    stamp=datetime.fromisoformat(report["utc"]).astimezone(timezone(timedelta(hours=8)))
    lines=[f"## 整任务指令加当前步骤，更新于北京时间 {stamp:%Y-%m-%d %H:%M}", ""]
    def estimate(stats):
        if not stats["n"]:
            return "—"
        return f"{stats['delta_pp']:+.1f} [{stats['ci95_pp'][0]:+.1f}, {stats['ci95_pp'][1]:+.1f}]"
    main=[]
    side=[]
    for item in report["interaction_goalstep_minus_taskcmd"]:
        task=item["task"]
        p,b=(next(r for r in rows if (r["condition"],r["model"],r["task"])==("goalstep",m,task)) for m in MODELS[1:])
        cmp=next(c for c in report["comparisons"] if (c["condition"],c["task"],c["metric"])==("goalstep",task,"official"))
        main.append([task,rate(p,"official"),rate(b,"official"),f"{p['completed']} / {b['completed']}",cmp["n"],estimate(cmp)])
        n=item["n"]
        nums=item["counts"]
        def both(pre):
            return f"{nums[pre+'_plain']}/{n} · {nums[pre+'_bn']}/{n}" if n else "—"
        side.append([task,n,both("goal"),estimate(item["goalstep"]),both("task"),estimate(item["taskcmd"]),estimate(item)])
    lines+=table(main,["任务","扩大普通成功／已测","扩大双路成功／已测","已完成（普通 / 双路，各50）","配对场景","双路减普通 pp [95% CI]"])
    bell=report["bell_expert"]
    bell_status=bell.get("status", "PENDING")
    bell_detail="扩大普通、扩大双路两个按铃模型格均排除。" if bell_status in ("FAIL","ERROR") else ""
    lines += [f"按铃专家验收 {bell_status}，通过 {bell.get('passed',0)}/{bell.get('attempted',0)} 场"
              f"（要求 {bell.get('required',10)}/10）。{bell_detail}"
              " [验收回执](../validation/semantic_step_gate_20261118/BELL_EXPERT_ACCEPTANCE.json)",""]
    episodes=report["prompt_tokens"].get("episodes", [])
    if episodes:
        lengths=[row["calls"] for row in episodes]
        ranges=["–".join(map(str, (min(c["length"] for c in calls),max(c["length"] for c in calls)))) for calls in lengths]
        calls=[c for group in lengths for c in group]
        lines+=[f"按完成时间的前三场共 {len(calls)} 次策略调用，含离散机器人状态的命令输入逐场范围为 {'、'.join(ranges)} token，"
                f"上限 {calls[0]['limit']}，截断 {sum(c['truncated'] for c in calls)} 次。采用已保存的实际状态与命令在 CPU 复算服务端预处理。"
                " [逐次读数](../validation/semantic_step_gate_20261118/PROMPT_TOKENS_FIRST3.json)",""]
    lines+=["taskcmd 固定每 50 个动作调用策略。goalstep 在步骤推进时立即重规划。只有四个掉点任务的正式配对差距明显收窄时，才启用已登记的 taskcmd_replan，在固定指令下按同一语义切换规则重规划。",""]
    lines+=["同一场景在两种命令、两种模型均有结果时纳入下表。区间以场景为单位配对 bootstrap。",""]
    lines+=table(side,["任务","四组共同场景","逐步命令 普通 · 双路","逐步差 pp [95% CI]","整任务命令 普通 · 双路","整任务差 pp [95% CI]","逐步差减整任务差 pp [95% CI]"])
    effects=[r for r in report["interaction_goalstep_minus_taskcmd"] if r["task"]!="click_bell"]
    goal_rows=[r for r in rows if r["condition"]=="goalstep" and r["task"]!="click_bell"]
    if all(r["completed"] == r["planned"] for r in goal_rows) and all(r["n"] for r in effects):
        # The four registered loss tasks get equal weight; the positive control stays in its own row.
        before=mean(r["taskcmd"]["delta_pp"] for r in effects)
        after=mean(r["goalstep"]["delta_pp"] for r in effects)
        difference=abs(after)-abs(before)
        direction="收窄" if difference < -1e-8 else "扩大" if difference > 1e-8 else "持平"
        sample_sizes="、".join(f"{r['task']} {r['n']}" for r in effects)
        lines += [f"四个掉点任务按任务等权，双路减普通由 {before:+.1f} pp 变为 {after:+.1f} pp，差距{direction}。"
                  f"各任务四组共同场景数为 {sample_sizes}。",""]
    lines+=["### 改序闭环",""]
    lines+=table([(r["condition"],r["task"],LABELS[r["model"]],rate(r,"official"),rate(r,"first_grasp"),rate(r,"changed_success"),
                   rate(r,"default_success"),rate(r,"grasp_compliant","planned_grasp_events"),f"{r['completed']}/50")
                  for r in rows if "changed_success" in r],
                 ["批次","任务","模型","官方成功","首次抓对","改序成功","默认序列成功","遵从抓取／计划抓取","进度"])
    lines+=["### 只计首次抓取的历史批次",""]
    lines+=table([(r["condition"],r["task"],LABELS[r["model"]],rate(r,"first_grasp"),r["completed"],r["use"])
                  for r in rows if r["use"]!="正式"],["批次","任务","模型","首次抓对／已测","原始完成数","口径"])
    lines+=["旧接触批的 changed_success 标为「旧切换器，无效」。原语义 RGB 使用「旁边」措辞。方向明确的 RGB 使用独立批次。",""]
    g=report["green_geometry"]
    lines+=["### 同场景叠块几何",""]
    if g["status"]=="complete":
        lines += [f"两模型共同完成 {g['shared']} 场，其中两边首抓均为指定蓝块 {g['both_blue_first']} 场。", ""]
        lines+=table([(LABELS[m],x["cohort"],x["green_step_entered"],x["green_grasped"],x["green_placed"],x["sequence_success"])
                      for m,x in g["stages"].items()],["模型","两边均先抓对蓝块","进入抓绿步骤","抓对绿块","绿块叠放到蓝块","改序终局成功"])
        lines+=table([(v["label"],v["n"],v["plain_median_cm"],v["bn_median_cm"],v["paired_delta_median_cm"])
                      for v in g["paired_distances"]],["量","双侧有测量的场景","普通中位 cm","双路中位 cm","逐场双路减普通中位 cm"])
    elif g["status"]=="waiting":
        lines += [f"等待扩大普通与扩大双路分别达到 30 场。当前已完成 {g['counts']['expanded_plain']} 和 {g['counts']['expanded_bn']} 场。",""]
    else:
        lines += [g["error"],""]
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
    for control, label in [(LEGACY,"旧改序首抓正确"),("semantic_cf_reorder","语义切换器改序成功")]:
        totals=report["common_totals"][control]
        if totals["n"]:
            parts=[f"{LABELS[m]} {totals['successes'][m]}/{totals['n']}" for m in totals["successes"]]
            lines += [label+"，积木两任务对应模型共同场景为"+"、".join(parts)+"。",""]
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
