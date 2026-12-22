"""Simulate the official openpi LIBERO protocol on fixed per-task initial states."""
from collections import deque
import hashlib
import importlib.util
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
ROOT = WORKSPACE / 'shared/benchmarks/LIBERO'
SRC = ROOT / 'libero/libero'
OUT = HERE / 'eval40x10'
REFERENCE = WORKSPACE / 'fore/benchmarks/openpi-fore-v2/examples/libero/main.py'
SUITES = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
sys.path[:0] = [str(ROOT), str(HERE.parent / '20261020_eae/code/pi05/packages/openpi-client/src')]
os.environ['LIBERO_CONFIG_PATH'] = str(OUT / 'libero_config')
from libero.libero import benchmark
from openpi_client import image_tools, msgpack_numpy

spec = importlib.util.spec_from_file_location('libero_official_example', REFERENCE)
example = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = example
spec.loader.exec_module(example)


def initial_hash(state):
    return hashlib.sha256(np.asarray(state).tobytes()).hexdigest()


def task_rows(suite, task_index):
    task = suite.get_task(task_index)
    states = suite.get_task_init_states(task_index)
    if len(states) < 10 or not Path(suite.get_task_bddl_file_path(task_index)).is_file():
        raise ValueError(f'Missing LIBERO inputs for {task.name}')
    return task, states


def manifest():
    rows = []
    for suite_name in SUITES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        if suite.n_tasks != 10:
            raise ValueError(f'Unexpected suite size {suite_name}: {suite.n_tasks}')
        for task_index in range(10):
            task, states = task_rows(suite, task_index)
            rows.append(dict(suite=suite_name, task=task.name, task_index=task_index,
                             prompt=task.language, initial_state_sha256=[initial_hash(s) for s in states[:10]]))
    return rows


def convert_image(image):
    image = np.ascontiguousarray(image[::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, 224, 224))


def episode(env, prompt, state, limit, connection, noise_rng, action_horizon=10, replan_steps=5):
    # LIBERO uses numpy during reset even when the following physics state is fixed.
    env.seed(7)
    np.random.seed(7)
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step(example.LIBERO_DUMMY_ACTION)
    plan = deque()
    for step in range(1, limit + 1):
        if not plan:
            element = {'observation/image': convert_image(obs['agentview_image']),
                       'observation/wrist_image': convert_image(obs['robot0_eye_in_hand_image']),
                       'observation/state': np.concatenate((obs['robot0_eef_pos'],
                           example._quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos'])),
                       'prompt': prompt}
            noise = noise_rng.standard_normal((action_horizon, 32), dtype=np.float32)
            connection.send_bytes(msgpack_numpy.packb({'observation': element, 'noise': noise}))
            actions = msgpack_numpy.unpackb(connection.recv_bytes())
            if actions.shape != (action_horizon, 7) or not np.isfinite(actions).all():
                raise ValueError(f'Invalid LIBERO policy actions {actions.shape}')
            plan.extend(actions[:replan_steps])
        obs, _, done, _ = env.step(plan.popleft().tolist())
        if done:
            return True, step
    return False, limit


def simulate(model, shard, fd, *, out=OUT, action_horizon=10, replan_steps=5):
    connection = Connection(fd)
    metadata = json.loads((out / 'scenes.json').read_text())
    for index, row in enumerate(metadata):
        if index % 8 != shard:
            continue
        task_dir = out / model / row['suite'] / str(row['task_index'])
        task_dir.mkdir(parents=True, exist_ok=True)
        suite = benchmark.get_benchmark_dict()[row['suite']]()
        task, states = task_rows(suite, row['task_index'])
        if (task.language, task.name) != (row['prompt'], row['task']):
            raise ValueError('Task/prompt differs from the evaluation manifest')
        np.random.seed(7)
        env, prompt = example._get_libero_env(task, example.LIBERO_ENV_RESOLUTION, 7)
        try:
            for ordinal in range(10):
                output = task_dir / f'{ordinal}.json'
                digest = initial_hash(states[ordinal])
                if digest != row['initial_state_sha256'][ordinal]:
                    raise ValueError('Initial state differs from the evaluation manifest')
                if output.exists():
                    prior = json.loads(output.read_text())
                    if (prior['initial_state_sha256'] != digest or prior['model'] != model
                            or prior.get('action_horizon', 10) != action_horizon
                            or prior.get('replan_steps', 5) != replan_steps):
                        raise ValueError(f'Incompatible earlier result: {output}')
                    continue
                noise_seed = [7, index, ordinal]
                success, steps = episode(env, prompt, states[ordinal], SUITES[row['suite']],
                                         connection, np.random.default_rng(noise_seed),
                                         action_horizon, replan_steps)
                result = dict(model=model, suite=row['suite'], task=task.name, task_index=row['task_index'],
                              episode=ordinal, initial_state_sha256=digest, reset_seed=7, noise_seed=noise_seed,
                              renderer=os.environ['LIBERO_EVAL_RENDERER'],
                              success=success, actions=steps, action_horizon=action_horizon,
                              replan_steps=replan_steps)
                temp = output.with_suffix('.tmp')
                temp.write_text(json.dumps(result))
                temp.replace(output)
        finally:
            env.close()
    connection.close()


if __name__ == '__main__':
    if sys.argv[1] == 'manifest':
        output = OUT / 'scenes.json'
        data = json.dumps(manifest(), indent=2)
        if output.exists() and output.read_text() != data:
            raise RuntimeError('Published scene manifest changed')
        output.write_text(data)
        print('Validated four suites, 40 tasks, 400 fixed initial states')
    else:
        simulate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
