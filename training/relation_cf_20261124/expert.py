"""Stack-scene experts sharing the blue-base/green-grasp prefix."""

import copy
import gc
import random
from contextlib import contextmanager
from math import dist

import numpy as np

import eae_run
import step_annotate
import step_captions


TASK = "stack_blocks_three"
RELATION_STEP = 6
CAMERAS = ("head", "left", "right")
BLOCKS = ("block1", "block2", "block3")


class Infeasible(Exception):
    """A plan or physical outcome failed for this fixed scene."""


class PrefixReached(Exception):
    """The native expert arrived at the green block placement primitive."""


@contextmanager
def scene(official, args, episode, seed):
    from envs.utils.create_actor import UnStableError

    env = official.class_decorator(TASK)
    try:
        random.seed(seed)
        try:
            env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **copy.deepcopy(args))
        except UnStableError as exc:
            raise Infeasible(f"native scene stability check failed: {exc}") from exc
        yield env
    finally:
        official.safe_close_env(env, clear_cache=True)
        gc.collect()


def play(env):
    # The official task picks red, green, blue. The experiment needs blue first.
    # Physical identities remain intact; only use the two actors in the request.
    env.last_actor = env.last_gripper = None
    for block in (env.block3, env.block2):
        try:
            env.pick_and_place_block(block)
        except AssertionError as exc:
            if "target_pose cannot be None" in str(exc):
                raise Infeasible("native expert found no grasp pose") from exc
            raise
        if not env.plan_success:
            raise Infeasible("native motion planning failed")


def prefix_paths(official, args, episode, seed):
    with scene(official, dict(args, save_freq=None), episode, seed) as env:
        native = env.place_actor

        def stop_at_green(actor, **kwargs):
            if actor is env.block2:
                if not env.plan_success:
                    raise Infeasible("planning failed before reaching green placement")
                raise PrefixReached
            return native(actor, **kwargs)

        env.place_actor = stop_at_green
        try:
            play(env)
        except PrefixReached:
            return dict(left_joint_path=copy.deepcopy(env.left_joint_path),
                        right_joint_path=copy.deepcopy(env.right_joint_path))
        raise RuntimeError("green placement boundary was not reached")


def pose_array(env):
    poses = [getattr(env, name).get_pose() for name in BLOCKS]
    return np.asarray([list(p.p) + list(p.q) for p in poses], dtype=np.float32)


def side_target(env, arm, native_pose, initial_bottom_z, side):
    blue = env.block3.get_pose().p
    red = env.block1.get_pose().p
    preferred = -1 if arm == "left" else 1
    sign = preferred if side == "arm_side" else -preferred
    target = list(native_pose)
    target[0] = float(blue[0] + sign * .08)
    target[1] = float(blue[1])
    # Native point 0 is the bottom. Read its actual initial world z.
    target[2] = initial_bottom_z
    if dist(target[:2], red[:2]) < .08:
        raise Infeasible(f"side {sign:+d} is too close to red")
    return sign, target


def verify_relation(env, arm, branch, sign, initial, frames):
    red, green, blue = pose_array(env)[:, :3].astype(np.float64)
    dx, dy, dz = (float(v) for v in green-blue)
    xy = float(np.hypot(dx, dy))
    green_table_dz = float(green[2]-initial[1,2])
    blue_table_dz = float(blue[2]-initial[2,2])
    opened = bool(getattr(env, "is_"+arm+"_gripper_open")())
    recent = np.asarray(frames[-6:])[:, 1:, :3]
    stable = float(np.max(np.linalg.norm(np.diff(recent, axis=0), axis=-1)))
    on = xy < .03 and abs(dz-.05) < .012
    beside = (abs(dx - sign*.08) < .025 and abs(dy) < .025
              and abs(green_table_dz) <= .015 and abs(dz) <= .015)
    centered = dist(blue[:2], (0., -.13)) < .03
    ok = env.plan_success and opened and centered and abs(blue_table_dz) <= .015 and stable < .005
    success = bool(ok and (on if branch == "true" else beside))
    return dict(success=success, plan_success=bool(env.plan_success), arm_open=opened,
                xy_m=xy, dz_m=dz, green_table_dz_m=green_table_dz, blue_table_dz_m=blue_table_dz,
                signed_dx_m=dx, dy_m=dy, side_sign=sign, stable_m=stable, centered_blue=centered)


def record_branch(official, args, episode, seed, paths, branch, side=None):
    with scene(official, args, episode, seed) as env:
        env.set_path_lst(dict(need_plan=False, **copy.deepcopy(paths)))
        initial = pose_array(env)
        initial_bottom_z = float(env.block2.get_functional_point(0)[2])
        actors = step_annotate.actors(env)
        joints, log, poses = [], [], []
        images = {name: [] for name in CAMERAS}
        step_annotate.instrument(env, joints, log)
        counted = env._take_picture

        def picture():
            obs = env.get_obs()["observation"]
            for name, camera in zip(CAMERAS, eae_run.CAMERAS):
                rgb = np.asarray(obs[camera]["rgb"])
                if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
                    raise ValueError(f"unexpected {camera} image {rgb.shape}, {rgb.dtype}")
                images[name].append(rgb.copy())
            poses.append(pose_array(env))
            counted()

        env._take_picture = picture
        native = env.place_actor
        chosen = {}

        def change_at_placement(actor, **kwargs):
            if actor is env.block2:
                if (len(log) != RELATION_STEP or env.left_cnt != len(paths["left_joint_path"])
                        or env.right_cnt != len(paths["right_joint_path"])):
                    raise RuntimeError("prefix joint path count/placement index differs from native plan")
                arm = str(kwargs["arm_tag"])
                chosen.update(arm=arm, sign=0)
                if branch == "cf_relation":
                    sign, pose = side_target(env, arm, kwargs["target_pose"], initial_bottom_z, side)
                    kwargs["target_pose"] = pose
                    chosen["sign"] = sign
                chosen["target_pose"] = list(map(float, kwargs["target_pose"]))
                env.need_plan = True
            return native(actor, **kwargs)

        env.place_actor = change_at_placement
        play(env)
        if len(log) != 8 or not chosen:
            raise RuntimeError("two complete native pick/place programs expected")
        steps = step_captions.Episode(TASK, dict(actors=actors, steps=log)).steps()
        labels = [dict(step=i, lo=s["start"], hi=s["end"], caption=s["caption"])
                  for i, s in enumerate(steps)]
        relation = "on" if branch == "true" else "beside"
        labels[RELATION_STEP]["caption"] = f"place the green block {relation} the blue block with the {chosen['arm']} arm"
        if (labels[0]["lo"] != 0 or labels[-1]["hi"] != len(joints)
                or any(s["hi"] <= s["lo"] for s in labels)):
            raise RuntimeError("camera/action sampling did not cover all eight steps")
        geometry = verify_relation(env, chosen["arm"], branch, chosen["sign"], initial, poses)
        meta = dict(success=geometry["success"], frames=len(joints), steps=labels,
                    relation_step=RELATION_STEP, arm=chosen["arm"], geometry=geometry,
                    initial_poses=initial.tolist(), initial_green_bottom_z=initial_bottom_z, target_pose=chosen["target_pose"])
        arrays = dict(qpos=np.asarray(joints, dtype=np.float32),
                      object_poses=np.asarray(poses, dtype=np.float32), **images)
        return meta, arrays
