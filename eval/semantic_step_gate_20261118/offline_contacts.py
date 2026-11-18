"""Replay archived control sequences to recover missing contact/TCP observations on a matching physical trajectory."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from offline_compare import E, W, SOURCES, atomic, cases, digest, key, read, start_positions
from semantic_monitor import _observe
from semantics import Goals

# Original native take_action measures these quantities after each action.
# A mismatch invalidates all subsequent replay measurements for that scene.
POSITION_TOL_M = 1e-5
JOINT_TOL_RAD = 1e-5


def load_native():
    sys.path.insert(0,str(E/"eval"))
    import eae_run
    sys.path.insert(0,str(eae_run.OFFICIAL))
    import run_native
    run_native.HERE=W/"offline_replay_runtime"
    (run_native.HERE/"logs").mkdir(exist_ok=True,parents=True)
    return run_native.load_runtime(f"offline-contacts-{os.getpid()}")[2]


def replay(case, saved, official, runtime):
    source,model,task,episode,folder=case
    complete=read(folder/"complete.json")
    recorded=read(folder/"step_state_trace.json")
    steps=recorded["expert_steps"]
    pending={s["step"]:s for s in saved["steps"] if s["new_while_old_held"]=="unknown" and
             (s["old_advance_command"] is None or not runtime.terminal_only)}
    if not pending:
        return
    last=max(int(s["old_advance_command"] or complete["steps"]) for s in pending.values())
    old=recorded["trace"]
    with np.load(folder/"trajectory.npz") as f:
        targets=f["commands"]
    with np.load(folder/"physical_trajectory.npz") as f:
        qpos=f["command_actual_after"]
        drives=f["command_drive_after"]
    if not len(targets)==len(qpos)==len(old)==complete["steps"]:
        raise ValueError(f"archive lengths differ for {key(case)}")
    taskargs,_=official.load_task_args(dict(task_name=task,task_config="demo_clean",policy_name="semantic_offline",
                                          ckpt_setting="30000"))
    taskargs.update(eval_mode=True,render_freq=0,eval_video_log=False,save_data=False)
    env=official.class_decorator(task)
    try:
        env.setup_demo(now_ep_num=episode,seed=complete["seed"],is_test=True,**copy.deepcopy(taskargs))
        if source=="reorder_contact_v2":
            original_goals=Goals(env,task)
            env.check_success=lambda: original_goals.sample()[0]
        initial=start_positions(source,task,episode)
        obs=_observe(env,initial,[])
        atoms=set(old[0]["objects"])
        if atoms!=set(initial):
            raise ValueError(f"Objects disagree at {key(case)}")
        init_delta=max(np.linalg.norm(np.subtract(initial[n],obs["objects"][n])) for n in atoms)
        row=dict(schema=1,source_key=key(case),seed=complete["seed"],model=model,task=task,episode=episode,
                 archive_sha256=complete.get("artifact_sha256",{}).get("trajectory.npz"),
                 monitor_sha256=digest(Path(__file__).with_name("semantic_monitor.py")),
                 terminal_only=runtime.terminal_only,comparison="Each replayed action checks object and end-effector xyz, both closed flags and actual joint positions against the saved original; retain only the verified prefix.",
                 position_tolerance_m=POSITION_TOL_M,joint_tolerance_rad=JOINT_TOL_RAD,initial_delta_m=float(init_delta),
                 last_matching_command=0,max_position_delta_m=0.0,max_joint_delta_rad=0.0,supplements={})
        if init_delta>POSITION_TOL_M:
            row.update(status="REPLAY_DIVERGED",first_mismatched_command=0)
            return row
        for i in range(last):
            if env.eval_success or env.take_action_cnt==env.step_lim:
                row.update(status="REPLAY_DIVERGED",first_mismatched_command=i+1,reason="early_native_termination")
                return row
            env.take_action(targets[i].copy(),action_type="qpos")
            truth=old[i]
            k=truth["k"]
            frames=steps[k]["frames"] if k in pending else []
            obs=_observe(env,atoms,frames)
            pos_delta=max(
                [np.linalg.norm(np.subtract(obs["objects"][obj],truth["objects"][obj])) for obj in atoms]+
                [np.linalg.norm(np.subtract(obs["state"][arm+"_ee"],truth["state"][arm+"_ee"])) for arm in ("left","right")])
            actual=np.asarray(env.robot.get_left_arm_real_jointState()[:6]+env.robot.get_right_arm_real_jointState()[:6])
            joint_delta=np.max(np.abs(actual-qpos[i]))
            closed_matches=all(obs["state"][a+"_closed"]==truth["state"][a+"_closed"] for a in ("left","right"))
            open_matches=all(obs["state"][a+"_open"]==bool(drives[i,j]>0.8) for a,j in (("left",6),("right",13)))
            if not (closed_matches and open_matches and pos_delta<=POSITION_TOL_M and joint_delta<=JOINT_TOL_RAD):
                row.update(status="REPLAY_DIVERGED",first_mismatched_command=i+1,first_mismatch_position_m=float(pos_delta),
                           first_mismatch_joint_rad=float(joint_delta),closed_matches=closed_matches,open_matches=open_matches)
                return row
            row["max_position_delta_m"]=max(row["max_position_delta_m"],float(pos_delta))
            row["max_joint_delta_rad"]=max(row["max_joint_delta_rad"],float(joint_delta))
            row["last_matching_command"]=i+1
            if frames:
                fill={name:obs[name] for name in ("fingers","bell_top","bell_point","task_success") if obs.get(name) or
                      (name=="task_success" and name in obs)}
                tcp={k:v for k,v in obs["state"].items() if k.endswith("_tcp")}
                if tcp:
                    fill["state"]=tcp
                row["supplements"][str(i+1)]=fill
        row["status"]="MATCHED_PENDING_WINDOW"
        return row
    finally:
        official.safe_close_env(env,clear_cache=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key",help="a source/model/task/episodeNNN key from OFFLINE_REPORT.json")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--terminal-only",action="store_true")
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error("invalid shard")
    report=read(W/"OFFLINE_REPORT.json")
    by_key={(x["source"],x["model"],x["task"],x["episode"]):x for x in report["rows"]}
    official=None
    count=0
    for case in cases():
        tag=key(case)
        row=by_key.get(case[:4])
        if row is None or (args.key and tag!=args.key):
            continue
        if not any(s["new_while_old_held"]=="unknown" and (not args.terminal_only or s["old_advance_command"] is None) for s in row["steps"]):
            continue
        if case[3]%args.shards!=args.shard:
            continue
        dest=W/"offline_replay"/(tag+".json")
        if dest.exists():
            existing=read(dest)
            if existing["monitor_sha256"]!=digest(Path(__file__).with_name("semantic_monitor.py")):
                raise RuntimeError(f"{dest}: archived replay used a different predicate version")
            if not existing["terminal_only"] or args.terminal_only:
                continue
        if official is None:
            official=load_native()
        outcome=replay(case,row,official,args)
        if dest.exists():
            prior=read(dest)
            outcome["prior_checks"]=prior.get("prior_checks",[])+[
                {k:prior.get(k) for k in ("terminal_only","status","last_matching_command","first_mismatched_command")}]
            outcome["supplements"]={**prior.get("supplements",{}),**outcome["supplements"]}
        atomic(dest,json.dumps(outcome,ensure_ascii=False)+"\n")
        print(tag,outcome["status"],outcome["last_matching_command"],flush=True)
        count+=1
        if args.limit is not None and count>=args.limit:
            break


if __name__=="__main__":
    main()
