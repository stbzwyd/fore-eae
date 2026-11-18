"""Rescore the old command schedule with the online predicates, without altering any rollout."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

import semantic_monitor as gate

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
W = E / "validation/semantic_step_gate_20261118"
TASKS = ("blocks_ranking_rgb", "stack_blocks_three", "pick_diverse_bottles", "pick_dual_bottles", "click_bell")
MODELS = ("expanded_plain", "expanded_bn")
SOURCES = {
    "stepcmd500": (E/"validation/stepcmd_closedloop_20261117", "runs", MODELS, TASKS),
    "reorder_contact_v2": (E/"validation/reorder_closedloop_20261117", "runs_contact_v2", ("B0", *MODELS), TASKS[:2]),
}


def read(path):
    return json.loads(path.read_text())


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(content)
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    for source,(root,runs,models,tasks) in SOURCES.items():
        for model in models:
            for task in tasks:
                folder = root/runs/model/task/"stepcmd/episodes"/task
                for path in sorted(folder.glob("episode[0-9][0-9][0-9]/complete.json")):
                    yield source,model,task,int(path.parent.name[7:]),path.parent


def key(case):
    return "/".join((case[0],case[1],case[2],f"episode{case[3]:03d}"))


def start_positions(source,task,episode):
    path = SOURCES[source][0]/"experts"/task/f"episode{episode:03d}"/"STEPS.json"
    return {name:actor["xyz"] for name,actor in read(path)["initial"].items() if name not in ("wall","table")}


def held_observations(first, cmd, objects):
    if first and cmd > first["command"]:
        return {}
    # The v2 observer exhaustively examined both closed arms and these three blocks
    # until its first event. Counts 0 and 2 below encode only the contacted-by-both test.
    observed = {(x["arm"],x["object"]) for x in first["observed"]} if first and cmd == first["command"] else set()
    return {a:{o:(2 if (a,o) in observed else 0) for o in objects} for a in ("left","right")}


def score(case):
    source,model,task,episode,folder = case
    complete = read(folder/"complete.json")
    raw = read(folder/"step_state_trace.json")
    frames = [step["frames"] for step in raw["expert_steps"]]
    advances = {e["step"]:e["commands"] for e in raw["events"]}
    trace = raw["trace"]
    initial = start_positions(source,task,episode)
    with np.load(folder/"physical_trajectory.npz") as physical:
        drive = physical["command_drive_after"]
    if len(trace) != len(drive) or len(trace) != complete["steps"]:
        raise ValueError(f"action count mismatch in {folder}")
    start = {"objects":initial, "state":{}}
    previous = initial
    entry_cmd = 0
    old_k = 0
    stable = dict.fromkeys(initial,0)
    seen = {}
    extra = W/"offline_replay"/(key(case)+".json")
    supplement = read(extra) if extra.exists() else {}
    live = supplement.get("supplements", {})
    first = complete.get("semantic", {}).get("first_grasp")
    for i,row in enumerate(trace):
        k,cmd = row["k"],row["commands"]
        if k != old_k or i+1 != cmd:
            raise ValueError(f"old k/command schedule mismatch in {folder} at {cmd}")
        if k == len(frames):
            break
        for name,xyz in row["objects"].items():
            stable[name] = stable[name]+1 if math.dist(xyz,previous[name]) < gate.STILL_M else 0
        previous = row["objects"]
        state = dict(row["state"])
        for arm,axis in (("left",6),("right",13)):
            val = float(drive[i,axis])
            if (val < 0.2) != state[arm+"_closed"]:
                raise ValueError(f"gripper state mismatch at {folder}:{cmd}")
            state[arm+"_open"] = val > 0.8
        sample = {"state":state, "objects":row["objects"]}
        if source=="reorder_contact_v2":
            sample["fingers"] = held_observations(first,cmd,initial)
        if task.startswith("pick_"):
            # take_action calls native check_success every physics tick and exits on the first positive.
            sample["task_success"] = bool(complete["success"] and cmd==len(trace))
        obs = live.get(str(cmd))
        if obs:
            sample["state"].update(obs.get("state",{}))
            for field in ("fingers","bell_top","bell_point","task_success"):
                if field in obs:
                    sample[field] = obs[field]
        rec = seen.setdefault(k,{"step":k,"verb":"+".join(sorted(set(f["verb"] for f in frames[k]))),
                                 "entry_command":entry_cmd,"old_advance_command":advances.get(k),
                                 "first_proven_true_while_old_held":None,"unknown_command_count":0})
        if cmd!=advances.get(k) and rec["first_proven_true_while_old_held"] is None:
            verdict = gate.all_known_or_false(gate.frame_predicate(f,sample,start,initial,cmd-entry_cmd,stable)[0] for f in frames[k])
            if verdict is True:
                rec["first_proven_true_while_old_held"]=cmd
            elif verdict is None:
                rec["unknown_command_count"]+=1
        if cmd==advances.get(k):
            start=sample
            entry_cmd=cmd
            old_k+=1
            stable=dict.fromkeys(initial,0)
    if old_k!=complete["max_k"]:
        raise ValueError(f"final k mismatch in {folder}")
    for s in seen.values():
        s["new_while_old_held"] = ("true" if s["first_proven_true_while_old_held"] is not None else
                                   "unknown" if s["unknown_command_count"] else "false")
    blocked = seen.get(old_k) if old_k<len(frames) else None
    return dict(source=source,model=model,task=task,episode=episode,seed=complete["seed"],path=str(folder.relative_to(E)),
                original_goal_success=complete["success"],last_old_step_index=old_k,total_steps=len(frames),
                old_terminal_stall=bool(blocked),terminal_verb=blocked["verb"] if blocked else None,
                terminal_new_while_old_held=blocked["new_while_old_held"] if blocked else "no_observed_terminal_stall",
                earlier_or_terminal_steps=dict(Counter(s["new_while_old_held"] for s in seen.values())),
                steps=list(seen.values()),replay_status=supplement.get("status"))


def group_rows(rows,fields):
    groups={}
    for row in rows:
        tag=tuple(row[f] for f in fields)
        group=groups.setdefault(tag,Counter())
        group["scenes"]+=1
        group[row["terminal_new_while_old_held"]]+=1
        group["any_step_positive_scenes"]+=int(bool(row["earlier_or_terminal_steps"].get("true")))
    return [dict(zip(fields,tag),**counts) for tag,counts in sorted(groups.items(),key=lambda item:str(item[0]))]


def run(workers):
    W.mkdir(exist_ok=True,parents=True)
    with (W/"offline_compare.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        return locked_run(workers)


def locked_run(workers):
    found=list(cases())
    version=":".join(digest(p) for p in (Path(__file__),Path(gate.__file__)))
    def one(case):
        folder=case[-1]
        cache=W/"offline_cache"/(key(case)+".json")
        extra=W/"offline_replay"/(key(case)+".json")
        signature=version+":"+",".join(str(p.stat().st_mtime_ns) for p in
                        [folder/"complete.json",folder/"step_state_trace.json",folder/"physical_trajectory.npz"]+([extra] if extra.exists() else []))
        if cache.exists():
            saved=read(cache)
            if saved.get("signature")==signature:
                return saved["row"]
        result=score(case)
        atomic(cache,json.dumps(dict(signature=signature,row=result),ensure_ascii=False))
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(one,found))
    groups=group_rows(rows,("source","task","model"))
    stamp=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    report=dict(status="SNAPSHOT_COMPLETE",utc=stamp,version=gate.VERSION,predicate_sha256=digest(Path(gate.__file__)),expected={"stepcmd500":500,"reorder_contact_v2":300},
                available=dict(Counter(r["source"] for r in rows)), terminal_by_cell=groups,
                terminal_by_verb=group_rows([r for r in rows if r["old_terminal_stall"]],("source","task","terminal_verb")),
                metric="Test each actually issued old step on its original entry snapshot. Terminal=true if the old gate never advanced during the episode but the semantic condition was witnessed on an executed action. For all-step lag, exclude the command on which the old gate advanced.",
                missing="true/false are established on the recorded trajectory. unknown means at least one action lacks a decisive contact or TCP measurement. A scene ending exactly when the previous step advanced has no observed actions for the next step.",
                rows=rows)
    atomic(W/"OFFLINE_REPORT.json",json.dumps(report,ensure_ascii=False,indent=1)+"\n")
    lines=["| 旧批次 | 任务 | 模型 | 已复核 | 末步卡住且新谓词满足 | 末步卡住且未满足 | 末步缺接触等信息 | 没有被卡的末步动作 | 任何步骤先满足的场数 |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append("| "+" | ".join(str(g.get(f,0)) for f in ("source","task","model","scenes","true","false","unknown","no_observed_terminal_stall","any_step_positive_scenes"))+" |")
    lines+=["",f"快照 {stamp}。原 stepcmd 已落盘 {report['available'].get('stepcmd500',0)}/500，修复接触版旧切换器已落盘 {report['available'].get('reorder_contact_v2',0)}/300。",
            "末步栏逐场检查旧切换器停留的最后一步。末列还包含旧切换器后来才放行的步骤。每场的步数、首次满足动作号与缺证动作数见 OFFLINE_REPORT.json。"]
    atomic(W/"OFFLINE_REPORT.md","\n".join(lines)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    report=run(args.workers)
    print(report["status"],report["available"])
