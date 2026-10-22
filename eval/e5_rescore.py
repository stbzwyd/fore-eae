"""E5 first-call re-scoring: both sides of the detection margin through op=score.

For the same instruction and candidates, op=check (sample_and_check, model-space actions) and op=score
(absolute actions -> input transform, zero padding) differ by mean -1.19, std 0.87 (step condition, e5_*_n8),
comparable to the within-call candidate spread (std 1.11). step_bon_report's margin mixes the two paths.
Images are not stored, so this replays the expert to each step start (deterministic, drift 0), checks that
op=check reproduces the stored first-call candidates, and scores them with op=score under both the rollout's
instruction and the true step caption. Writes results/<out>/<task>/episodeNNN/step{k}_{cond}.npz only.

  SIM python, one worker per shard; needs a check_qlora checkQ_5k server on --port:
  python e5_rescore.py --source results/e5_first_n8 --out results/e5_first_n8_rescore --shard 0 --num-shards 8 --port 60600
"""
import argparse
import contextlib
import copy
import gc
import json
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np

import eae_run
import step_annotate
from eae_launch import atomic
from step_artifacts import save_npz
from step_eval import candidate_noise
from step_oracle import replay_start


def score(client, images, state, lang, actions):
    answer = client.predict_action(dict(image=images, state=state, lang=lang, actions=actions, op='score'))
    if not answer.get('ok'): raise RuntimeError(str(answer))
    return np.asarray(answer['data']['check'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    # load_runtime changes the working directory to the RoboTwin checkout.
    args.source, args.out = args.source.resolve(), args.out.resolve()
    spec = json.loads((args.source/'spec.json').read_text())
    sys.path.insert(0, str(eae_run.OFFICIAL))
    from run_native import load_runtime
    ev, _, official = load_runtime(f'EAE-rescore-{args.source.name}-{args.shard}')
    client = ev.WebsocketClientPolicy('127.0.0.1', args.port)
    meta = client.get_server_metadata()
    assert meta['checkpoint'] == spec['checkpoint'] and meta['variant'] == spec['variant'] and meta.get('check'), meta
    status = args.out/f'worker{args.shard}.json'
    try:
        for index, scene in enumerate(eae_run.scenes(spec['tasks'], spec['episodes'], spec.get('scene_panel'))):
            if index % args.num_shards != args.shard: continue
            task, episode = scene['task'], scene['episode']
            source = args.source/task/f'episode{episode:03d}'
            out = args.out/task/f'episode{episode:03d}'
            if (out/'result.json').exists() or not (source/'result.json').exists(): continue
            result = json.loads((source/'result.json').read_text())
            if result.get('skipped'):
                atomic(out/'result.json', dict(scene, skipped=result['skipped'], rows=[], complete=True)); continue
            initial, log, paths, _ = pickle.loads((source/'expert.pkl').read_bytes())
            objects = result['objects']
            taskargs, _ = official.load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='EAE', ckpt_setting='eae'))
            taskargs.update(eval_mode=True, render_freq=0, eval_video_log=False, save_data=False)

            def build(**extra):
                env = official.class_decorator(task)
                with step_annotate.replay_planner() if not extra.get('need_plan', True) else contextlib.nullcontext():
                    env.setup_demo(now_ep_num=episode, seed=scene['seed'], is_test=True, **dict(copy.deepcopy(taskargs), **extra))
                return env

            started, rows = time.monotonic(), []
            out.mkdir(parents=True, exist_ok=True)
            try:
                by_step = {}
                for r in result['rollouts']:
                    if (source/f"step{r['step']}_{r['condition']}.npz").exists():
                        by_step.setdefault(r['step'], []).append(r)
                for k, rs in sorted(by_step.items()):
                    atomic(status, dict(task=task, episode=episode, step=k, time=time.time()))
                    env = replay_start(build, official, taskargs, paths, k)
                    try:
                        obs = env.get_obs()
                        images = [np.asarray(obs['observation'][c]['rgb']) for c in eae_run.CAMERAS]
                        state = np.asarray(obs['joint_action']['vector'])
                    finally:
                        official.safe_close_env(env, clear_cache=True)
                        del env; gc.collect()
                    for r in rs:
                        with np.load(source/f"step{r['step']}_{r['condition']}.npz") as archive:
                            stored = dict(archive)
                        cands, count = stored['cands'][0], stored['cands'].shape[1]
                        assert int(stored['call_start'][0]) == 0
                        # Reproduction check: same obs + same noise must regenerate the stored first-call candidates.
                        noise = candidate_noise(scene['seed'], episode, k, 0, count)
                        answer = client.predict_action(dict(image=images, state=state, lang=r['instruction'], noise=noise, op='check'))
                        if not answer.get('ok'): raise RuntimeError(str(answer))
                        regen, recheck = np.asarray(answer['data']['actions']), np.asarray(answer['data']['check'])
                        inst = score(client, images, state, r['instruction'], cands)
                        true = score(client, images, state, r['caption'], cands)
                        save_npz(out/f"step{k}_{r['condition']}.npz", score_inst=inst, score_true=true, stored_check=stored['check'][0],
                                 stored_check_true=stored['check_true'][0], regen_check=recheck, chosen=stored['chosen'][0])
                        rows.append(dict(step=k, condition=r['condition'], instruction=r['instruction'], caption=r['caption'],
                                         regen_action_max_abs=float(np.abs(regen-cands).max()),
                                         regen_check_max_abs=float(np.abs(recheck[:, 0]-stored['check'][0][:, 0]).max()),
                                         true_vs_stored_max_abs=float(np.abs(true[:, 0]-stored['check_true'][0][:, 0]).max())))
                atomic(out/'result.json', dict(scene, rows=rows, complete=True, elapsed_s=time.monotonic()-started))
            except BaseException:
                atomic(out/'execution_error.json', dict(error=traceback.format_exc(), elapsed_s=time.monotonic()-started))
                raise
        atomic(status, dict(phase='complete', time=time.time()))
    finally:
        client.close()


if __name__ == '__main__':
    main()
