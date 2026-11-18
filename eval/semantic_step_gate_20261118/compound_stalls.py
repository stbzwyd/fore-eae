"""Rescore both hands at every action of a terminal compound step."""
import json
from pathlib import Path
import sys

from semantic_monitor import frame_predicate


def examine(row, trace):
    step = row["blocked_step"]
    k, frames = step["index"], step["frames"]
    entry_command = row["step_events"][-1]["commands"] if k else 0
    if len(trace) != row["steps"] or (k and trace[entry_command - 1]["commands"] != entry_command):
        raise ValueError("Trace does not contain the registered step entry")
    # The initial simultaneous-grasp step needs no relative pose. Every relative
    # motion in the registered compound steps begins after a recorded advance.
    if not k and any(f["verb"] != "grasp" for f in frames):
        raise ValueError("Missing initial geometry for a new class of compound step")
    entry = trace[entry_command - 1] if k else {}
    arms = [f'{f["arm"]} {f["verb"]}' for f in frames]
    ever = dict.fromkeys(arms, False)
    retreat = {a:dict(physical=False, timeout=False) for a,f in zip(arms, frames)
               if f["verb"] == "retract"}
    if len(set(arms)) != len(frames) or any(f["verb"] == "place" for f in frames):
        raise ValueError(f"Unrecognized compound step with overlapping labels or placement: {frames}")
    first_joint_pass = None
    actions = trace[entry_command:]
    for cmd, sample in enumerate(actions, start=entry_command+1):
        if sample["commands"] != cmd or sample["k"] != k:
            raise ValueError("Unexpected discontinuity in terminal step")
        simultaneous = True
        for a, frame in zip(arms, frames):
            ready, info = frame_predicate(frame, sample, entry, {}, cmd-entry_command, {})
            if ready is None:
                raise ValueError(f"Missing live evidence for {a} at command {cmd}")
            ever[a] |= ready
            simultaneous &= ready
            if a in retreat:
                # Re-evaluate with age zero to isolate the physical alternative.
                physical, _ = frame_predicate(frame, sample, entry, {}, 0, {})
                retreat[a]["physical"] |= physical
                retreat[a]["timeout"] |= info["timeout_reached"]
        if simultaneous and first_joint_pass is None:
            first_joint_pass = cmd
    missing = [a for a in arms if not ever[a]]
    if not actions:
        outcome = "切步后无执行动作"
        retreat = {}
    elif first_joint_pass is not None:
        outcome = "有同一动作全部通过但未切步"
    elif missing:
        outcome = "全程未满足 " + "、".join(missing)
    else:
        outcome = "两手各曾满足，时间未重合"
    return dict(step_index=k, actions_observed=len(actions), ever=ever, first_joint_pass_command=first_joint_pass,
                outcome=outcome, retreat={a:("开爪指令且末端抬高达标" if flags["physical"] else
                "仅超时放行" if flags["timeout"] else "物理条件与超时均未达到") for a,flags in retreat.items()})


if __name__ == "__main__":
    results = {}
    for name in json.load(sys.stdin):
        folder = Path(name)
        try:
            row = json.loads((folder / "result.json").read_text())
            trace = json.loads((folder / "step_state_trace.json").read_text())["trace"]
            results[name] = examine(row, trace)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            results[name] = dict(outcome="归档轨迹缺失或不一致", error=str(exc), retreat={})
    json.dump(results, sys.stdout, ensure_ascii=False)
