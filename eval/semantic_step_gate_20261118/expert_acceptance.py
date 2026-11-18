"""Replay frozen expert actions to completion and test every semantic transition."""
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / "eval/stepcmd_closedloop_20261117"))
from closed_common import atomic, now, read, sha, W as OLD
sys.path.insert(0, str(E / "eval"))
import eae_run
sys.path.insert(0, str(eae_run.OFFICIAL))
from run_native import load_runtime
from semantic_monitor import Monitor, VERSION, SEMANTICS_VERSION

OUT = E / "validation/semantic_step_gate_20261118"
TASKS = ("stack_blocks_three", "blocks_ranking_rgb", "pick_diverse_bottles")
PER_TASK = 10


def replay(official, scene):
    task, ep = scene["task"], scene["episode"]
    source = OLD / "experts" / task / f"episode{ep:03d}"
    steps = read(source / "STEPS.json")
    actions = np.load(source / "actions.npy", allow_pickle=False)
    assert len(actions) and actions.shape[1:] == (14,) and np.isfinite(actions).all()
    args, _ = official.load_task_args(dict(task_name=task, task_config="demo_clean",
                                           policy_name="semantic_gate_expert", ckpt_setting="eae"))
    args.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
    env = official.class_decorator(task)
    try:
        env.setup_demo(now_ep_num=ep, seed=scene["seed"], is_test=True, **copy.deepcopy(args))
        env.set_instruction(instruction=scene["language"])
        monitor = Monitor(env, steps["initial"], steps["log"], steps["steps"])
        native_success = env.check_success
        first = None
        earliest_after_advance = None
        original_limit = int(env.step_lim)
        # Some official tasks finish before the stored expert's last retreat. For
        # this replay only, record native success on each native physics substep
        # but let the complete saved command execute, including its physical tail.
        # Outside take_action (including monitor.advance) check_success stays native.
        def record_official_success():
            nonlocal first
            if native_success() and first is None:
                first = dict(command=count, k_before_action=monitor.k)
            return False

        env.step_lim = max(original_limit, len(actions))
        last_checks = []
        for count, action in enumerate(actions, start=1):
            env.check_success = record_official_success
            try:
                env.take_action(action.copy(), action_type="qpos")
            finally:
                env.check_success = native_success
            if env.take_action_cnt != count:
                raise RuntimeError(f"Native replay skipped command {count} (actual {env.take_action_cnt})")
            k_before = monitor.k
            monitor.advance(env, count)
            if first and earliest_after_advance is None:
                earliest_after_advance = monitor.k
            if monitor.k != k_before:
                last_checks = []
            elif monitor.k < len(steps["steps"]):
                last_checks.append(dict(command=count, checks=monitor.last_diagnostics))
        success = bool(native_success())
        stats = monitor.report()
        return dict(scene=scene, pass_gate=bool(success and monitor.k == len(steps["steps"])),
                    task_success=success, official_first_success=first,
                    k_after_first_success_action=earliest_after_advance,
                    original_step_limit=original_limit, commands=env.take_action_cnt,
                    expert_action_count=len(actions), steps_sha256=sha(source / "STEPS.json"),
                    actions_sha256=sha(source / "actions.npy"), **stats), last_checks
    finally:
        official.safe_close_env(env, clear_cache=True)


def main():
    panel = read(OLD / "PANEL.json")["scenes"]
    state = dict(status="RUNNING", utc=now(), hostname=socket.gethostname(), pid=os.getpid(),
                 gpu=os.environ["CUDA_VISIBLE_DEVICES"], gate_version=VERSION, contact_version=SEMANTICS_VERSION,
                 monitor_sha256=sha(HERE / "semantic_monitor.py"), expert_runner_sha256=sha(Path(__file__)),
                 counts={task: dict(required=PER_TASK, attempted=0, passed=0) for task in TASKS},
                 rows=[], first_failure=None)
    report = OUT / "EXPERT_ACCEPTANCE.json"
    def save():
        state["utc"] = now()
        atomic(report, state)
    save()
    try:
        _, _, official = load_runtime("semantic-step-gate-expert")
        for task in TASKS:
            for scene in panel[task][:PER_TASK]:
                ep = scene["episode"]
                state["current"] = dict(task=task, episode=ep, seed=scene["seed"])
                save()
                row, trail = replay(official, scene)
                dest = OUT / "expert" / task / f"episode{ep:03d}"
                atomic(dest / "RESULT.json", row)
                counts = state["counts"][task]
                counts["attempted"] += 1
                counts["passed"] += int(row["pass_gate"])
                state["rows"].append(dict(task=task, episode=ep, outcome=row["pass_gate"],
                                          task_success=row["task_success"], max_k=row["max_k"],
                                          total_steps=row["total_steps"], path=str(dest / "RESULT.json")))
                if not row["pass_gate"]:
                    atomic(dest / "BLOCKED_PREDICATES.json", trail)
                    state["first_failure"] = dict(**state["current"], blocked_step=row["blocked_step"],
                                                  task_success=row["task_success"], commands=row["commands"],
                                                  k_after_first_success_action=row["k_after_first_success_action"],
                                                  predicate_history=str(dest / "BLOCKED_PREDICATES.json"))
                    state["status"] = "FAIL"
                    save()
                    return 1
                save()
            if state["counts"][task]["passed"] != PER_TASK:
                raise RuntimeError(f"Missing frozen scenes for {task}")
        state["status"] = "PASS"
    except Exception:
        state["status"] = "FAIL"
        state["first_failure"] = dict(**state.get("current", {}), technical_error=traceback.format_exc())
        save()
        return 1
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
