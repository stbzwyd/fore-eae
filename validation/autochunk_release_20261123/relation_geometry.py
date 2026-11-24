"""Measure 3-D green-on-blue placement in the archived reordered stack rollouts."""

import json
from math import dist, hypot
from statistics import median

from analyze import HERE, RUNS, TASK, load


def geometry(frame):
    green = frame["objects"]["block2"]
    blue = frame["objects"]["block3"]
    dx, dy, dz = (100 * (g - b) for g, b in zip(green, blue))
    return dict(dx_cm=dx, dy_cm=dy, dz_cm=dz, xy_cm=hypot(dx, dy))


def read_release(model, row, entry):
    root = RUNS / model / TASK / "episodes" / TASK / f"episode{row['episode']:03}"
    saved = load(root / "step_state_trace.json")
    trace = saved["trace"]
    place, = saved["expert_steps"][6]["frames"]
    assert (place["obj"], place["target"]) == ("block2", "block3")
    j = row["first_open_action"]
    i = row["last_closed_before_open"]
    segment = trace[i-1:j]
    assert segment[0]["commands"] == i and segment[-1]["commands"] == j
    arm = place["arm"] + "_ee"
    ee_start = segment[0]["state"][arm]
    ee_end = segment[-1]["state"][arm]
    at_open = geometry(segment[-1])
    assert abs(at_open["xy_cm"] - row["post_open_gap_cm"]) < 1e-6
    start_z = trace[0]["objects"]["block2"][2]
    # Keep twenty actions of follow-up only when all twenty were recorded.
    after = j + 20
    follow = None
    if after <= len(trace):
        point = trace[after-1]
        follow = geometry(point)
        follow["green_at_table"] = abs(point["objects"]["block2"][2] - start_z) <= .015
        recent_pos = [f["objects"]["block2"] for f in trace[after-6:after]]
        follow["green_still_last_five"] = all(dist(a,b) < .005 for a,b in zip(recent_pos, recent_pos[1:]))
    placement_path = trace[entry-1:j]
    green_z_delta = 100 * (segment[-1]["objects"]["block2"][2] - segment[0]["objects"]["block2"][2])
    return dict(episode=row["episode"], seed=row["seed"], local_pass=row["placement_passed"],
                at_onset=geometry(segment[0]), at_open=at_open, after_20=follow,
                endpoint=geometry(trace[-1]), green_z_delta_cm=green_z_delta,
                ee_z_delta_cm=100*(ee_end[2]-ee_start[2]),
                max_ee_excursion_cm=100*max(dist(ee_start, f["state"][arm]) for f in segment),
                min_placement_xy_cm=min(geometry(f)["xy_cm"] for f in placement_path))


def summarize(rows):
    following = [r["after_20"] for r in rows if r["after_20"] is not None]
    parallel = [r["at_open"] for r in rows if abs(r["at_open"]["dz_cm"]) <= 1.5
                and r["at_open"]["xy_cm"] >= 3 and abs(r["at_open"]["dy_cm"]) < 2.5]
    dx = [abs(g["dx_cm"]) for g in parallel]
    return dict(n=len(rows), local_pass=sum(r["local_pass"] for r in rows),
                open_same_level=sum(abs(r["at_open"]["dz_cm"]) <= 1.5 for r in rows),
                open_at_stack_height=sum(abs(r["at_open"]["dz_cm"] - 5) < 1.2 for r in rows),
                no_xy_alignment_entire_placement=sum(r["min_placement_xy_cm"] >= 3 for r in rows),
                transverse_same_row=len(dx), same_row_abs_dx_cm_min_median_max=
                [min(dx), median(dx), max(dx)] if dx else None,
                median_xy_at_open_cm=median(r["at_open"]["xy_cm"] for r in rows),
                median_dz_onset_cm=median(r["at_onset"]["dz_cm"] for r in rows),
                median_dz_open_cm=median(r["at_open"]["dz_cm"] for r in rows),
                median_green_z_delta_cm=median(r["green_z_delta_cm"] for r in rows),
                median_ee_z_delta_cm=median(r["ee_z_delta_cm"] for r in rows),
                ee_excursion_under_half_cm=sum(r["max_ee_excursion_cm"] < .5 for r in rows),
                observed_after_20=len(following),
                table_side_and_still_after_20=sum(f["green_at_table"] and f["green_still_last_five"]
                                                 and abs(f["dz_cm"]) <= 1.5 and f["xy_cm"] >= 3
                                                 for f in following))


def rgb_reference():
    task = "blocks_ranking_rgb"
    episodes = RUNS.parent / "goalstep" / "expanded_bn" / task / "episodes" / task
    measured = []
    for root in sorted(episodes.glob("episode*")):
        result = load(root / "result.json")
        if result["complete"] and result["native_success"]:
            measured.append(geometry(load(root / "step_state_trace.json")["trace"][-1]))
    return dict(n=len(measured), median_abs_dx_cm=median(abs(g["dx_cm"]) for g in measured),
                median_abs_dy_cm=median(abs(g["dy_cm"]) for g in measured))


def main():
    prev = load(HERE / "PRECHECK.json")["models"]
    cohort = load(HERE / "REPORT.json")["models"]
    report = dict(task=TASK, condition="reorder", distance_units="cm", models={},
                  same_row="At first fully open: absolute vertical gap <=1.5 cm, horizontal distance >=3 cm, "
                  "and absolute y-offset <2.5 cm; x spacing reported from the selected rows.",
                  height_window="On-top vertical window: green center 5 +/- 1.2 cm above blue.",
                  rgb_goalstep_success_reference=rgb_reference())
    for model, data in prev.items():
        entries = {s["episode"]: s["entry_action"] for s in cohort[model]["episodes"] if s.get("first_open")}
        rows = [read_release(model,r,entries[r["episode"]]) for r in data["rows"]]
        far = [r for r in rows if r["at_open"]["xy_cm"] >= 3]
        near = [r for r in rows if r["at_open"]["xy_cm"] < 3]
        report["models"][model] = dict(outside=summarize(far), inside=summarize(near), rows=rows)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
