"""G2: retry-from-state oracle. How many failed E1 episodes could one re-sample rescue, if a detector told the
policy at command b that the episode is going wrong?

For every failed episode of a source E1 run (fixed arm), the worker rebuilds the same official scene, replays the
source's executed commands[:b] through the official take_action path (deterministic replay, checked against the
source's physical trace), then continues with the same policy and a fresh noise replicate until the episode ends
(success or the official step limit, which includes the replayed b commands; no reset, no extra budget).
Branch points b = fraction * step_limit (rounded to a call boundary). b = 0 is a full restart (episode best-of-2,
not realisable without a reset); b > 0 is a realisable mid-episode retry.
Control branches (replicate 0 = the source's own noise) measure how often an identical continuation reproduces the
source failure (sim + server determinism); a rescue rate should be read against it.
Each branch records every call's images/state/actions (rollout.npz) as labelled data for a learned detector (G1).

Config: results/<name>/g2_config.json (written by g2_launch.py before eae_launch.main):
  {"source": ["e1_b0_exec25_dev1", "e1_b0_exec25_dev2"], "fractions": [0, 0.25, 0.5, 0.75],
   "replicate_base": 100, "control_fraction": 0.5, "control_episodes": 8, "record": true}
Outputs: results/<name>/<task>/episodeNNN/b{b:04d}_r{R}/{result.json, rollout.npz, trajectory.npz, physical_trajectory.*}
and results/<name>/<task>/episodeNNN/result.json once all branches of the episode exist.
  launched by: g2_launch.py (eae_launch.py --arm step --worker g2_retry.py)
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from eae_run import CAMERAS, OFFICIAL, atomic, noise, scenes

HERE = Path(__file__).resolve().parent


def source_episode(config, task, episode):
    for name in config['source']:
        path = HERE/'results'/name/task/f'episode{episode:03d}'
        if (path/'result.json').exists():
            return path, json.loads((path/'result.json').read_text())
    raise FileNotFoundError(f'{task} {episode} not in {config["source"]}')


def work_items(spec, config):
    """(scene, b, replicate) for every branch of every failed source episode, in a fixed order."""
    execute, items, controls = spec['execute'], [], 0
    for scene in scenes(spec['tasks'], spec['episodes']):
        _, src = source_episode(config, scene['task'], scene['episode'])
        if src['success']:
            continue
        assert src['execute'] == execute and src['arm'] == 'fixed' and not src.get('replicate'), src['name']
        limit = src['step_limit']
        for i, f in enumerate(config['fractions']):
            items.append((scene, int(round(f*limit/execute))*execute, config['replicate_base']+i))
        if controls < config.get('control_episodes', 0):
            items.append((scene, int(round(config['control_fraction']*limit/execute))*execute, 0)); controls += 1
    return items


def branches_of(items, scene):
    return [(b, r) for s, b, r in items if s['task'] == scene['task'] and s['episode'] == scene['episode']]


def finish_episode(out, scene, src, branches):
    rows = []
    for b, r in branches:
        path = out/f'b{b:04d}_r{r}'/'result.json'
        if not path.exists():
            return
        rows.append(json.loads(path.read_text()))
    retry = [x for x in rows if x['replicate'] != 0]
    # success = rescued by a retry branch; calls/aborts keep eae_launch.summarize happy
    atomic(out/'result.json', dict(scene, source=src['name'], source_success=src['success'], branches=rows,
                                   success=any(x['success'] for x in retry), steps=src['steps'],
                                   calls=[], aborts=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out_root, execute = Path(spec['out']), spec['execute']
    config = json.loads((out_root/'g2_config.json').read_text())
    sys.path.insert(0, str(OFFICIAL))
    from physical_trace_official import PhysicalTrace
    from run_native import load_runtime
    items = work_items(spec, config)  # before load_runtime: it chdirs into RoboTwin (paths here are absolute)
    sources = {}
    for scene in scenes(spec['tasks'], spec['episodes']):
        sources[scene['task'], scene['episode']] = source_episode(config, scene['task'], scene['episode'])
    ev, _, official = load_runtime(f"G2-{spec['name']}-{args.shard}")
    client = ev.WebsocketClientPolicy('127.0.0.1', args.port)
    meta = client.get_server_metadata()
    assert meta['checkpoint'] == spec['checkpoint'] and meta['variant'] == spec['variant'], meta
    status = out_root/f'worker{args.shard}.json'
    done = 0
    try:
        # source successes need no branch: their episode result is written by the shard owning the scene
        for index, scene in enumerate(scenes(spec['tasks'], spec['episodes'])):
            src_dir, src = sources[scene['task'], scene['episode']]
            out = out_root/scene['task']/f"episode{scene['episode']:03d}"
            if src['success'] and index % args.num_shards == args.shard and not (out/'result.json').exists():
                atomic(out/'result.json', dict(scene, source=src['name'], source_success=True, branches=[], success=True,
                                               steps=src['steps'], calls=[], aborts=0))
        for index, (scene, b, replicate) in enumerate(items):
            if index % args.num_shards != args.shard:
                continue
            task, episode = scene['task'], scene['episode']
            src_dir, src = sources[task, episode]
            ep_out = out_root/task/f'episode{episode:03d}'
            out = ep_out/f'b{b:04d}_r{replicate}'
            if (out/'result.json').exists():
                done += 1; finish_episode(ep_out, scene, src, branches_of(items, scene)); continue
            out.mkdir(parents=True, exist_ok=True)
            source_commands = np.load(src_dir/'trajectory.npz')['commands']
            with np.load(src_dir/'physical_trajectory.npz') as z:
                source_after, source_state = z['command_actual_after'], z['command_policy_state']
            taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
            taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
            atomic(status, dict(phase='setup', task=task, episode=episode, b=b, replicate=replicate, done=done, time=time.time()))
            env = official.class_decorator(task); trace = None; started = time.monotonic()
            commands, calls = [], []
            record = dict(images=[], state=[], actions=[], command_index=[])
            try:
                env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **copy.deepcopy(taskargs))
                env.set_instruction(instruction=scene['language']); obs = env.get_obs(); trace = PhysicalTrace(env)
                for action in source_commands[:b]:
                    assert not official.is_episode_end(env), 'source episode ended during replay'
                    trace.execute(action, np.asarray(obs['joint_action']['vector']).copy()); commands.append(action.copy())
                    obs = env.get_obs()
                replay = dict(qpos_err=float(np.abs(trace.commands[-1]['actual_after']-source_after[b-1]).max()) if b else 0.0,
                              state_err=float(np.abs(np.asarray(obs['joint_action']['vector'])-source_state[b]).max()))
                while not official.is_episode_end(env):
                    images = [np.asarray(obs['observation'][k]['rgb']) for k in CAMERAS]
                    state = np.asarray(obs['joint_action']['vector']).copy()
                    sample_noise = noise(scene['seed'], episode, len(commands)//execute, replicate)
                    answer = client.predict_action(dict(image=images, state=state, lang=scene['language'], noise=sample_noise))
                    if not answer.get('ok'): raise RuntimeError(str(answer))
                    data = answer['data']; actions = np.asarray(data['actions'])
                    assert data['noise_sha256'] == hashlib.sha256(sample_noise.tobytes()).hexdigest()
                    assert actions.shape == (50, 14) and np.isfinite(actions).all()
                    calls.append(dict(command_index=len(commands), wall_s=data['wall_s']))
                    if config.get('record'):
                        record['images'].append(images); record['state'].append(state); record['actions'].append(actions)
                        record['command_index'].append(len(commands))
                    for action in actions[:execute]:
                        if official.is_episode_end(env): break
                        trace.execute(action, np.asarray(obs['joint_action']['vector']).copy()); commands.append(action.copy())
                        obs = env.get_obs()
                    atomic(status, dict(phase='evaluating', task=task, episode=episode, b=b, replicate=replicate,
                                        commands=len(commands), done=done, time=time.time()))
                physical = trace.save(out)
                assert physical['complete'] and physical['command_count'] == len(commands)
                np.savez_compressed(out/'trajectory.npz', commands=np.asarray(commands))
                if config.get('record') and record['images']:
                    shots = record.pop('images')
                    images = {f'image_{cam}': np.stack([s[i] for s in shots]).astype(np.uint8) for i, cam in enumerate(CAMERAS)}
                    np.savez_compressed(out/'rollout.npz', **images, state=np.asarray(record['state'], np.float32),
                                        actions=np.asarray(record['actions'], np.float32),
                                        command_index=np.asarray(record['command_index']))
                success_at = next((i+1 for i, row in enumerate(trace.commands) if row['success_after']), None)
                atomic(out/'result.json', dict(task=task, episode=episode, seed=scene['seed'], b=b, replicate=replicate,
                                               success=bool(env.eval_success), success_at=success_at, steps=len(commands),
                                               step_limit=int(env.step_lim), calls=calls, replay=replay,
                                               source=src['name'], elapsed_s=time.monotonic()-started))
                done += 1
                finish_episode(ep_out, scene, src, branches_of(items, scene))
            except BaseException:
                if trace is not None: trace.save(out)
                atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
                raise
            finally:
                official.safe_close_env(env, clear_cache=True)
        atomic(status, dict(phase='complete', done=done, time=time.time()))
    finally:
        client.close()


if __name__ == '__main__':
    main()
