"""Run one deterministic LIBERO-Plus shard with a policy served over a Pipe."""
import argparse
from collections import deque
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PLUS = WORKSPACE / 'fore/benchmarks/LIBERO-plus'
HISTORICAL = HERE.parent / '20261010_v14_benchmarks'
CLIENT = HERE.parent / '20261020_eae/code/pi05/packages/openpi-client/src'
OUT = HERE / 'eval_plus'
SUITE_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
RESET_SEED = 7
REPLAN_STEPS = 5
PROTOCOL = 'libero_plus_released_pi05_r0'


def plus_environment(base_env):
    """Return settings for a new sim process without importing simulation libraries."""
    env = dict(base_env)
    prefix = HISTORICAL / 'plus_native/prefix'
    lib = prefix / 'usr/lib/x86_64-linux-gnu'
    env.update(
        LIBERO_CONFIG_PATH=str(OUT / 'libero_config'),
        MAGICK_HOME=str(HISTORICAL / 'plus_native/magick'),
        MAGICK_CONFIGURE_PATH=str(prefix / 'etc/ImageMagick-6'),
        MAGICK_CODER_MODULE_PATH=str(lib / 'ImageMagick-6.9.12/modules-Q16/coders'),
    )
    for name, paths in [('PYTHONPATH', [PLUS, HISTORICAL / 'plus_pylibs', CLIENT]),
                        ('LD_LIBRARY_PATH', [lib])]:
        env[name] = os.pathsep.join([*(str(p) for p in paths),
                                     *(part for part in env.get(name, '').split(os.pathsep) if part)])
    return env


def episode(env, state, prompt, limit, connection, noise_seed, action_horizon=10,
            replan_steps=REPLAN_STEPS):
    import numpy as np
    from openpi_client import image_tools, msgpack_numpy
    from robosuite.utils.transform_utils import quat2axisangle

    env.seed(RESET_SEED)
    random.seed(RESET_SEED)
    np.random.seed(RESET_SEED)
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.] * 6 + [-1.])
    noise = np.random.default_rng(noise_seed)
    actions = deque()
    for step in range(1, limit + 1):
        if not actions:
            element = {'prompt': prompt, 'observation/state': np.concatenate((
                obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                obs['robot0_gripper_qpos']))}
            for key, image_key in [('observation/image', 'agentview_image'),
                                   ('observation/wrist_image', 'robot0_eye_in_hand_image')]:
                image = np.ascontiguousarray(obs[image_key][::-1, ::-1])
                element[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(image, 224, 224))
            request = {'observation': element,
                       'noise': noise.standard_normal((action_horizon, 32), dtype=np.float32)}
            connection.send_bytes(msgpack_numpy.packb(request))
            chunk = msgpack_numpy.unpackb(connection.recv_bytes())
            if chunk.shape != (action_horizon, 7) or not np.isfinite(chunk).all():
                raise ValueError(f'Invalid Plus policy response: shape={chunk.shape}')
            actions.extend(chunk[:replan_steps])
        obs, _, done, _ = env.step(actions.popleft().tolist())
        if done:
            return True, step
    return False, limit


def simulate(model, shard, fd, shards, limit, *, out=OUT, action_horizon=10,
             replan_steps=REPLAN_STEPS):
    import numpy as np
    import libero.libero as libero
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from eval_plus_panel import allow_numpy_states

    if not Path(libero.__file__).resolve().is_relative_to(PLUS):
        raise RuntimeError(f'Expected the Plus simulator, imported {libero.__file__}')
    if Path(libero.get_libero_path('bddl_files')).resolve() != PLUS / 'libero/libero/bddl_files':
        raise RuntimeError('Active simulator configuration points outside the Plus benchmark')
    manifest = json.loads((out / 'scenes.json').read_text())
    if len(manifest) != 10030 or not 0 <= shard < shards:
        raise ValueError(f'Invalid Plus panel or shard: {len(manifest)}, {shard}/{shards}')
    suites = {}
    written = 0
    with Connection(fd) as connection:
        for index in range(shard, len(manifest), shards):
            row = manifest[index]
            suite_name, tid, task_name = row['suite'], row['task_index'], row['task']
            output = out / model / suite_name / f'{tid}.json'
            prompt = row['prompt']
            digest, = row['initial_state_sha256']
            noise_seed = [RESET_SEED, index, 0]
            identity = dict(protocol=PROTOCOL, model=model, task=task_name, suite=suite_name,
                            task_index=tid, episode=0, category=row['category'], prompt=prompt,
                            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                            initial_state_sha256=digest, reset_seed=RESET_SEED, noise_seed=noise_seed,
                            renderer=os.environ['LIBERO_EVAL_RENDERER'], replan_steps=replan_steps)
            if (action_horizon, replan_steps) != (10, REPLAN_STEPS):
                identity['action_horizon'] = action_horizon
                identity['protocol'] = f'libero_plus_pi05_h{action_horizon}_exec{replan_steps}_r0'
            if output.is_file():
                existing = json.loads(output.read_text())
                if (any(existing.get(k) != v for k, v in identity.items())
                        or type(existing.get('success')) is not bool):
                    raise ValueError(f'Incompatible saved episode: {output}')
                continue
            if suite_name not in suites:
                # The benchmark prints the full task-order array when constructing each suite.
                with redirect_stdout(io.StringIO()):
                    suites[suite_name] = benchmark.get_benchmark_dict()[suite_name]()
            suite = suites[suite_name]
            task = suite.get_task(tid)
            with allow_numpy_states():
                state = suite.get_task_init_states(tid)[0]
            if (task.name != task_name or task.language != prompt
                    or hashlib.sha256(np.asarray(state).tobytes()).hexdigest() != digest):
                raise ValueError(f'Frozen task, prompt or initial state differs: {suite_name}/{tid}')
            random.seed(RESET_SEED)
            np.random.seed(RESET_SEED)
            # The Plus wrapper parses the virtual suffix to apply the viewpoint,
            # initial robot state and sensor noise before opening the actual BDDL.
            env = OffScreenRenderEnv(bddl_file_name=str(suite.get_task_bddl_file_path(tid)),
                                     camera_heights=256, camera_widths=256)
            try:
                if 'bddl_prompt' in row and row['bddl_prompt'] != env.language_instruction:
                    raise ValueError(f'BDDL language differs: {suite_name}/{tid}')
                success, steps = episode(env, state, prompt, SUITE_STEPS[suite_name], connection,
                                         noise_seed, action_horizon, replan_steps)
            finally:
                env.close()
            result = dict(**identity, success=success, actions=steps,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(result))
            tmp.replace(output)
            written += 1
            print(f'{model} {suite_name}/{tid} success={int(success)} actions={steps}', flush=True)
            if limit is not None and written >= limit:
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['bottleneck', 'official'])
    parser.add_argument('shard', type=int)
    parser.add_argument('fd', type=int)
    parser.add_argument('--shards', type=int, default=8)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    simulate(args.model, args.shard, args.fd, args.shards, args.limit)
