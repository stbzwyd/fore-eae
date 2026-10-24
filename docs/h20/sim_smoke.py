"""H20 smoke test: build one official RoboTwin scene, render the cameras, replay the expert, check success.
Usage: $SIM sim_smoke.py <task> <episode> <out.npz>; run the same command on A100 and H20 and compare the npz files."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval')
import eae_run
sys.path.insert(0, str(eae_run.OFFICIAL))
from run_native import load_runtime

task, episode, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve()
_, _, official = load_runtime('SMOKE')
scene = next(iter(eae_run.scenes([task], [episode], None)))
taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
t0 = time.monotonic()
env = official.class_decorator(task)
env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **taskargs)
obs = env.get_obs()
images = {name: cam['rgb'] for name, cam in obs['observation'].items() if 'rgb' in cam}
print('seed', scene['seed'], 'setup_s', round(time.monotonic() - t0, 1), {k: (v.shape, float(v.mean())) for k, v in images.items()}, flush=True)
qpos0 = np.asarray(obs['joint_action']['vector'])
t0 = time.monotonic()
env.play_once()
ok = bool(env.plan_success and env.check_success())
print('expert plan_success', env.plan_success, 'check_success', ok, 'play_s', round(time.monotonic() - t0, 1), flush=True)
np.savez_compressed(out, qpos0=qpos0, ok=ok, **{f'img_{k}': v for k, v in images.items()})
official.safe_close_env(env, clear_cache=True)
