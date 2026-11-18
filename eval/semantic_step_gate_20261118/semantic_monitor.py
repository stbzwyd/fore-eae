"""Action-boundary semantic step gates for the five RoboTwin closed-loop tasks."""

import math
from pathlib import Path
import sys

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL / "reorder_closedloop_20261117"))
from semantics import SEMANTICS_VERSION, contacting_gripper_entities, entity_of, gripper_entities

VERSION = "semantic_step_gate_20261118_v1"
if SEMANTICS_VERSION != "contact_entities_v2":
    raise ImportError(f"Unexpected contact semantics: {SEMANTICS_VERSION}")

ARMS = ("left", "right")
LIFT_M = 0.04
STACK_XY_M = 0.03
BLOCK_HEIGHT_M = 0.05  # Side length of RoboTwin stack_blocks_three cubes, not a world z.
STACK_Z_TOL_M = 0.012  # Same height tolerance as reorder semantics.block_goal.
TABLE_Z_TOL_M = 0.015
STILL_M = 0.005
STILL_ACTIONS = 5
RETREAT_ACTIONS = 30


def all_known_or_false(values):
    """Three-valued conjunction for old traces, where contact can be unobserved."""
    values = tuple(values)
    if False in values:
        return False
    return None if None in values else True


def _delta_z(now, start):
    return None if now is None or start is None else float(now[2] - start[2])


def frame_predicate(frame, sample, entry, initial_xyz, age, stable):
    """Return (truth, measurements). None means the archival observation is missing."""
    verb, arm, obj = frame["verb"], frame["arm"], frame.get("obj")
    state = sample.get("state", {})
    poses = sample.get("objects", {})
    xyz = poses.get(obj)
    opened = state.get(f"{arm}_open")
    closed = state.get(f"{arm}_closed")
    checks = {}
    info = {"verb": verb, "arm": arm, "object": obj}
    if verb in {"grasp", "lift", "move_onto"}:
        fingers = sample.get("fingers", {}).get(arm, {}).get(obj)
        checks["closed"] = closed
        checks["both_fingers_touch"] = None if fingers is None else fingers >= 2
        info["finger_count"] = fingers
        if verb == "lift":
            dz = _delta_z(xyz, entry.get("objects", {}).get(obj))
            checks["lifted_4cm"] = None if dz is None else dz >= LIFT_M
            info["object_dz_m"] = dz
        if verb == "move_onto":
            # Final is_open=False carry in BOTH bottle tasks. Their native success
            # checks both bottles' goal locations while the policy still holds them.
            checks["bottles_at_native_goal"] = sample.get("task_success")
    elif verb == "place":
        checks["released"] = opened
        relation = frame.get("relation")
        if relation == "on":
            target = frame["target"]
            other = poses.get(target)
            dxy = None if xyz is None or other is None else math.dist(xyz[:2], other[:2])
            dz = _delta_z(xyz, other)
            checks["xy_under_3cm"] = None if dxy is None else dxy < STACK_XY_M
            checks["one_block_higher"] = None if dz is None else abs(dz - BLOCK_HEIGHT_M) < STACK_Z_TOL_M
            info.update(target=target, xy_m=dxy, relative_z_m=dz)
        elif relation in (None, "next_to"):
            dz = _delta_z(xyz, initial_xyz.get(obj))
            count = stable.get(obj)
            checks["on_table"] = None if dz is None else abs(dz) <= TABLE_Z_TOL_M
            checks["five_still_actions"] = None if count is None else count >= STILL_ACTIONS
            info.update(z_from_scene_start_m=dz, consecutive_still_actions=count)
        else:
            raise ValueError(f"Unsupported place relation {frame}")
    elif verb in ("raise", "retract"):
        dz = _delta_z(state.get(f"{arm}_ee"), entry.get("state", {}).get(f"{arm}_ee"))
        lifted = all_known_or_false([opened, None if dz is None else dz >= LIFT_M])
        checks["released_and_raised_or_timeout"] = True if age >= RETREAT_ACTIONS else lifted
        info.update(opened=opened, end_effector_dz_m=dz, age_actions=age, timeout_reached=age >= RETREAT_ACTIONS)
    elif verb == "press" and obj == "bell":
        checks["this_hand_touched_bell_top"] = sample.get("bell_top", {}).get(arm)
    elif verb == "hover" and obj == "bell":
        # click_bell's first primitive approaches the top and closes the hand.
        # Measure the tool center relative to the live target, not an expert wrist.
        point, tcp = sample.get("bell_point"), state.get(f"{arm}_tcp")
        dxy = None if tcp is None or point is None else math.dist(tcp[:2], point[:2])
        dz = _delta_z(tcp, point)
        checks["closed"] = closed
        checks["above_bell_xy"] = None if dxy is None else dxy < 0.03
        # grasp_dis=0.1 in the native hover, with up to 2.5cm approach tolerance.
        checks["at_hover_height"] = None if dz is None else 0 <= dz <= 0.125
        info.update(xy_m=dxy, z_above_top_m=dz)
    else:
        raise ValueError(f"Unsupported semantic step frame {frame}")
    ready = all_known_or_false(checks.values())
    return ready, dict(info, checks=checks, ready=ready)


def _bell_top(env, arm, point):
    target = entity_of(env.bell.actor)
    fingers = gripper_entities(env, arm)
    for contact in env.scene.get_contacts():
        a, b = (entity_of(body) for body in contact.bodies)
        other = b if a == target else a if b == target else None
        if other not in fingers:
            continue
        for event in contact.points:
            offsets = [abs(float(a - b)) for a, b in zip(event.position, point)]
            if offsets[0] < 0.025 and offsets[1] < 0.025 and offsets[2] < 0.03:
                return True
    return False


def _xyz(point):
    return [float(x) for x in point[:3]]


def _observe(env, objects, frames):
    state = {}
    for arm in ARMS:
        state[arm + "_ee"] = _xyz(env.get_arm_pose(arm))
        state[arm + "_closed"] = bool(getattr(env, "is_" + arm + "_gripper_close")())
        state[arm + "_open"] = bool(getattr(env, "is_" + arm + "_gripper_open")())
    sample = {"state": state, "objects": {key: _xyz(getattr(env, key).get_pose().p) for key in objects},
              "fingers": {}, "bell_top": {}}
    for frame in frames:
        verb, arm, obj = frame["verb"], frame["arm"], frame.get("obj")
        if verb in ("grasp", "lift", "move_onto"):
            count = len(contacting_gripper_entities(env, arm, getattr(env, obj)))
            sample["fingers"].setdefault(arm, {})[obj] = count
            if verb == "move_onto" and "task_success" not in sample:
                sample["task_success"] = bool(env.check_success())
        if verb in ("hover", "press") and obj == "bell":
            point = _xyz(env.bell.get_contact_point(0))
            sample["bell_point"] = point
            if verb == "hover":
                state[arm + "_tcp"] = _xyz(getattr(env.robot, "get_" + arm + "_tcp_pose")())
            else:
                sample["bell_top"][arm] = _bell_top(env, arm, point)
    return sample


class Monitor:
    """Latch at most one whole step per executed action. Both arms must pass together."""

    def __init__(self, env, initial, log, steps):
        self.steps = steps
        if not steps or any(not s["frames"] for s in steps):
            raise ValueError("Each semantic step needs at least one frame")
        self.objects = [name for name in initial if name not in ("wall", "table")]
        self.k = 0
        self.events, self.trace = [], []
        self.last_diagnostics = []
        self.last_command = self.entry_command = 0
        self.entry = _observe(env, self.objects, [])
        self.initial_xyz = self.entry["objects"]
        self.previous = self.entry["objects"]
        self.stable = dict.fromkeys(self.objects, 0)

    def caption(self):
        return self.steps[min(self.k, len(self.steps)-1)]["caption"]

    def advance(self, env, command_count):
        if command_count != self.last_command + 1:
            raise ValueError(f"Expected next action {self.last_command+1}, got {command_count}")
        self.last_command = command_count
        active = self.k < len(self.steps)
        frames = self.steps[self.k]["frames"] if active else []
        sample = _observe(env, self.objects, frames)
        self.trace.append(dict(commands=command_count, k=self.k, **sample))
        for name, xyz in sample["objects"].items():
            self.stable[name] = self.stable[name]+1 if math.dist(xyz, self.previous[name]) < STILL_M else 0
        self.previous = sample["objects"]
        if not active:
            return
        evaluated = [frame_predicate(frame, sample, self.entry, self.initial_xyz,
                                     command_count - self.entry_command, self.stable) for frame in frames]
        self.last_diagnostics = [info for _, info in evaluated]
        if any(ready is None for ready, _ in evaluated):
            raise RuntimeError(f"Live predicates missing measurements: {self.last_diagnostics}")
        if all(ready for ready, _ in evaluated):
            self.events.append(dict(step=self.k, commands=command_count, caption=self.caption(),
                                    checks=self.last_diagnostics))
            self.k += 1
            self.entry_command = command_count
            self.entry = sample
            self.stable = dict.fromkeys(self.objects, 0)
            self.last_diagnostics = []

    def report(self):
        blocked = None
        if self.k < len(self.steps):
            step = self.steps[self.k]
            blocked = dict(index=self.k, caption=step["caption"], frames=step["frames"],
                           checks=self.last_diagnostics, elapsed_actions=self.last_command-self.entry_command)
        return dict(max_k=self.k, total_steps=len(self.steps), step_events=self.events,
                    blocked_step=blocked, gate_version=VERSION, contact_version=SEMANTICS_VERSION)
