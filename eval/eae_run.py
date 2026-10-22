"""One RoboTwin sim worker for EAE evaluation arms (official scenes, noise contract and take_action path).

Arms (all re-query the policy at the end of a chunk; they differ only in *early* re-queries):
  fixed   : execute the first --execute actions of every chunk (E1 execute-horizon sweep; 50 = official).
  log     : fixed 50, plus foresight residuals logged at every check offset (calibration / AUROC data).
  monitor : abort the chunk at check offset k when residual_k > threshold[task][k].
  random  : abort at each check offset with probability --rate (trigger-matched control for monitor).
  bon     : best-of-N: --candidates chunks per call from one shared prefix pass (candidate r uses replicate-r
            noise, so candidate 0 is the official noise); execute the first --execute actions of the one chosen
            by --select: score (step check instruction score), medoid (least summed L2 to the other candidates
            over the executed part), random, first.

Residual at offset k: mean over cameras/dims of (pred_k - (z(t+k) - z(t) - mean_k) / std_k)^2, i.e. the
training target computed online from the frozen base-SigLIP features the server returns.
Checks only read observations the official loop already renders (no extra simulation steps or renders).
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
FORE = next(p for p in HERE.parents if p.name == 'fore')
OFFICIAL = FORE/'v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
CONTRACT = OFFICIAL/'official_eval_contract.json'
STATS = RUN/'features/siglip_base_meanpool/delta_stats.npz'
CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(path)


def noise(scene_seed, episode, call, replicate=0):
    """Official noise contract (official_adapter.noise); replicate > 0 gives independent same-scene rollouts."""
    entropy = [42, scene_seed, episode, call] + ([replicate] if replicate else [])
    return np.random.default_rng(np.random.SeedSequence(entropy)).standard_normal((50, 32)).astype(np.float32)


def trigger_draw(scene_seed, episode, call, k):
    return np.random.default_rng(np.random.SeedSequence([7, scene_seed, episode, call, k])).random()


def select(rule, candidates, check, entropy):
    """Index of the executed candidate. candidates (n, execute, 14) absolute actions; check (n, 3)."""
    if rule == 'score':
        return int(np.argmax(check[:, 0]))
    if rule == 'medoid':
        flat = candidates.reshape(len(candidates), -1)
        return int(np.argmin(np.linalg.norm(flat[:, None]-flat[None], axis=-1).sum(1)))
    if rule == 'random':
        return int(np.random.default_rng(np.random.SeedSequence([9, *entropy])).integers(len(candidates)))
    assert rule == 'first', rule
    return 0


def scenes(tasks, episodes, panel_dir=None):
    """Official evaluation scenes, or our own expert-accepted panels (build_panels.py) for training rollouts."""
    out = []
    if panel_dir:
        for task in tasks:
            accepted = json.loads((Path(panel_dir)/f'{task}.json').read_text())['accepted']
            out += [dict(task=task, episode=i, **s) for i, s in enumerate(accepted) if i in episodes]
        return out
    cfg = json.loads(CONTRACT.read_text())
    for task in tasks:
        assert task in cfg['panels'], task
        out += [dict(task=task, **s) for s in cfg['panels'][task]['scenes'] if s['episode'] in episodes]
    return out


class Residual:
    def __init__(self, offsets):
        stats = np.load(STATS)
        assert tuple(stats['offsets']) == tuple(offsets), (stats['offsets'], offsets)
        self.offsets = list(offsets)
        self.mean, self.std = stats['mean'].astype(np.float32), stats['std'].astype(np.float32)

    def __call__(self, k, pred, z0, z):
        i = self.offsets.index(k)
        target = (z - z0 - self.mean[i]) / self.std[i]
        return float(np.mean(np.square(pred[i] - target)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True, help='arm spec json written by eae_launch.py')
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    arm, out_root = spec['arm'], Path(spec['out'])
    assert arm in ('fixed', 'log', 'monitor', 'random', 'bon'), arm
    execute = spec.get('execute', 50) if arm in ('fixed', 'bon') else 50
    sys.path.insert(0, str(OFFICIAL))
    from physical_trace_official import PhysicalTrace
    from run_native import load_runtime
    ev, video, official = load_runtime(f"EAE-{spec['name']}-{args.shard}")
    client = ev.WebsocketClientPolicy('127.0.0.1', args.port)
    meta = client.get_server_metadata()
    assert meta['checkpoint'] == spec['checkpoint'] and meta['variant'] == spec['variant'], meta
    foresight = arm in ('log', 'monitor')
    assert not foresight or meta['foresight'], 'arm needs a foresight server'
    assert arm != 'bon' or spec['select'] != 'score' or meta.get('check'), 'score selection needs a step check server'
    offsets = meta['offsets']
    checks = [k for k in offsets if k < 50]
    residual = Residual(offsets) if foresight else None
    thresholds = spec.get('thresholds')
    replicate = spec.get('replicate', 0)
    keep = foresight or spec.get('record')  # save every call's inputs (rollout labels for verifier training)
    status = out_root/f'worker{args.shard}.json'
    completed = 0
    try:
        for index, scene in enumerate(scenes(spec['tasks'], spec['episodes'], spec.get('scene_panel'))):
            if index % args.num_shards != args.shard:
                continue
            task, episode = scene['task'], scene['episode']
            out = out_root/task/f'episode{episode:03d}'
            if (out/'result.json').exists():
                completed += 1; continue
            out.mkdir(parents=True, exist_ok=True)
            taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
            taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)
            atomic(status, dict(phase='setup', task=task, episode=episode, completed=completed, time=time.time()))
            env = official.class_decorator(task); recorder = None; trace = None; started = time.monotonic()
            commands, calls = [], []
            record = dict(images=[], state=[], actions=[], z0=[], pred=[], z=[])  # foresight arms: inputs/outputs of every check
            try:
                env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **copy.deepcopy(taskargs))
                env.set_instruction(instruction=scene['language']); obs = env.get_obs(); trace = PhysicalTrace(env)
                if spec.get('video'):
                    recorder = video.Recorder(out, obs['observation']['head_camera']['rgb'], 10)
                    env.eval_video_path = str(out); env._set_eval_video_ffmpeg(recorder.process)
                pending = None  # previous chunk awaiting its k=50 residual (taken from the next infer's z)
                while not official.is_episode_end(env):
                    images = [np.asarray(obs['observation'][k]['rgb']) for k in CAMERAS]
                    state = np.asarray(obs['joint_action']['vector']).copy()
                    if arm == 'bon':
                        sample_noise = np.stack([noise(scene['seed'], episode, len(calls), r) for r in range(spec['candidates'])])
                        request = dict(image=images, state=state, lang=scene['language'], noise=sample_noise, op='check')
                    else:
                        sample_noise = noise(scene['seed'], episode, len(calls), replicate)
                        request = dict(image=images, state=state, lang=scene['language'], noise=sample_noise)
                    answer = client.predict_action(request)
                    if not answer.get('ok'): raise RuntimeError(str(answer))
                    data = answer['data']; actions = np.asarray(data['actions'])
                    assert data['noise_sha256'] == hashlib.sha256(sample_noise.tobytes()).hexdigest()
                    if arm == 'bon':
                        candidates, check = actions, np.asarray(data['check'])
                        chosen = select(spec['select'], candidates[:, :execute], check, [scene['seed'], episode, len(calls)])
                        actions = candidates[chosen]
                    assert actions.shape == (50, 14) and np.isfinite(actions).all()
                    if pending is not None and 50 in offsets:
                        pending['residual'][50] = residual(50, pending.pop('pred'), pending.pop('z0'), np.asarray(data['z']))
                        record['z'][-1][offsets.index(50)] = np.asarray(data['z'])
                    pending = None
                    call = dict(command_index=len(commands), wall_s=data['wall_s'], residual={}, abort=None)
                    if arm == 'bon':
                        call.update(chosen=chosen, check=check.tolist())
                    calls.append(call)
                    pred = np.asarray(data['pred']) if foresight else None
                    z0 = np.asarray(data['z']) if foresight else None
                    if keep:
                        record['images'].append(images); record['state'].append(state); record['actions'].append(actions)
                    if foresight:
                        record['z0'].append(z0)
                        record['pred'].append(pred); record['z'].append(np.full((len(offsets), *z0.shape), np.nan, np.float32))
                    for step, action in enumerate(actions[:execute]):
                        if official.is_episode_end(env): break
                        before = np.asarray(obs['joint_action']['vector']).copy()
                        trace.execute(action, before); commands.append(action.copy())
                        obs = env.get_obs()
                        done = step+1
                        if done not in checks or done == execute or official.is_episode_end(env):
                            continue
                        if foresight:
                            current = [np.asarray(obs['observation'][k]['rgb']) for k in CAMERAS]
                            reply = client.predict_action(dict(image=current, state=np.asarray(obs['joint_action']['vector']),
                                                               lang=scene['language'], op='encode'))
                            if not reply.get('ok'): raise RuntimeError(str(reply))
                            call['residual'][done] = residual(done, pred, z0, np.asarray(reply['data']['z']))
                            record['z'][-1][offsets.index(done)] = np.asarray(reply['data']['z'])
                        if arm == 'monitor':
                            limit = thresholds[task][str(done)] if task in thresholds else thresholds['*'][str(done)]
                            if call['residual'][done] > limit:
                                call['abort'] = done; break
                        elif arm == 'random' and trigger_draw(scene['seed'], episode, len(calls)-1, done) < spec['rate']:
                            call['abort'] = done; break
                    if foresight and call['abort'] is None and len(commands)-call['command_index'] == 50:
                        pending = dict(residual=call['residual'], pred=pred, z0=z0)
                    atomic(status, dict(phase='evaluating', task=task, episode=episode, commands=len(commands),
                                        calls=len(calls), completed=completed, time=time.time()))
                if recorder is not None:
                    recorder.finish(out/'evaluation.mp4'); recorder = None
                physical = trace.save(out)
                np.savez_compressed(out/'trajectory.npz', commands=np.asarray(commands))
                if keep:
                    # lets other monitors (bolt-on MLP, other checkpoints' heads, verifiers) be trained/scored offline
                    shots = record.pop('images')  # cameras may differ in resolution: one array per camera
                    images = {f'image_{cam}': np.stack([s[i] for s in shots]).astype(np.uint8) for i, cam in enumerate(CAMERAS)}
                    lowdim = dict(state=np.asarray(record.pop('state'), np.float32), actions=np.asarray(record.pop('actions'), np.float32))
                    if foresight:
                        np.savez_compressed(out/'foresight.npz', offsets=np.asarray(offsets), **images, **lowdim,
                                            **{k: np.asarray(v, np.float16) for k, v in record.items()})
                    else:
                        np.savez_compressed(out/'rollout.npz', **images, **lowdim,
                                            command_index=np.asarray([c['command_index'] for c in calls]))
                assert physical['complete'] and physical['command_count'] == len(commands)
                row = dict(scene, name=spec['name'], arm=arm, execute=execute, variant=spec['variant'],
                           checkpoint=spec['checkpoint'], rate=spec.get('rate'), replicate=replicate, complete=True,
                           candidates=spec.get('candidates'), select=spec.get('select'),
                           success=bool(env.eval_success), steps=len(commands), step_limit=int(env.step_lim),
                           calls=calls, aborts=sum(c['abort'] is not None for c in calls),
                           elapsed_s=time.monotonic()-started)
                atomic(out/'result.json', row); completed += 1
            except BaseException:
                if trace is not None: trace.save(out)
                atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
                raise
            finally:
                if recorder is not None: recorder.finish()
                official.safe_close_env(env, clear_cache=True)
        atomic(status, dict(phase='complete', completed=completed, time=time.time()))
    finally:
        client.close()


if __name__ == '__main__':
    main()
