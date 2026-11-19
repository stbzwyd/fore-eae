"""T1/T2 on frozen rank-zero expert frames and the actual expanded-bottleneck policy."""
import argparse
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRAMES = ROOT / 'validation/sibling_swap_probe_20261116'


def checks(report):
    sys.path[:0] = [str(ROOT/'training/scaleup_20261104'), str(ROOT/'eval'), str(ROOT/'training')]
    import serve_scale
    import eae_config
    serve_scale.install('bottleneck')
    _, cfg = eae_config.build_config(variant='check', exp_name='supplement_preflight')
    from eae_serve import EaeAdapter
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from supplement_model import SupplementConfig, WRISTS, HEAD, camera_slices, wrist_kv
    from craft_model_20261031 import preprocess

    panel = json.loads((FRAMES/'PANEL.json').read_text())
    checkpoint = Path(panel['models']['expanded_bn']['checkpoint'])
    if checkpoint.name != '9000' or checkpoint.parent.name != 'scaleup_20261104_bottleneck_s42':
        raise ValueError(f'Unexpected service checkpoint {checkpoint}')
    report['checkpoint'] = str(checkpoint)
    report['devices'] = [str(device) for device in jax.local_devices()]
    policy = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={'num_steps': 10})
    adapter = EaeAdapter(policy, None, False)
    params = nnx.state(policy._model).to_pure_dict()
    if 'supp_alpha' in params:
        raise ValueError('The serving baseline unexpectedly contains the wrist gate')
    new_cfg = SupplementConfig(**dataclasses.asdict(cfg.model))
    model = new_cfg.load(dict(params, supp_alpha=jnp.array(0., dtype=jnp.float32)))
    model.eval()
    report['baseline_class'] = type(policy._model).__name__
    report['supplement_class'] = type(model).__name__
    report['supp_alpha'] = float(model.supp_alpha.value)
    if report['baseline_class'] != 'CraftObjectiveFixPi0':
        raise ValueError(report['baseline_class'])
    sample = nnx_utils.module_jit(model.sample_actions)
    print('Loaded expanded serving policy and wrist model.', flush=True)
    t1 = report['T1'] = []
    for i, task in enumerate(panel['tasks']):
        scene = panel['scenes'][task][0]
        path = FRAMES/'inputs'/task/'episode000/observations.npz'
        with np.load(path, allow_pickle=False) as data:
            images = [data[c][0] for c in ('head','left','right')]
            _, obs = adapter._observation(images, data['state'][0], scene['language'])
            frame = int(data['frames'][0])
        noise = np.random.default_rng(np.random.SeedSequence([20261119, i])).standard_normal(
            (1, model.action_horizon, model.action_dim), dtype=np.float32)
        key = jax.random.key(i)
        original = np.asarray(policy._sample_actions(key, obs, noise=jnp.asarray(noise), num_steps=10))
        updated = np.asarray(sample(key, obs, noise=jnp.asarray(noise), num_steps=10))
        diff = float(np.max(np.abs(original.astype(np.float32) - updated.astype(np.float32))))
        row = dict(task=task, scene_seed=scene['seed'], frame=frame, source=str(path),
                   noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
                   output_shape=list(original.shape), max_abs_diff=diff, exactly_equal=bool(np.array_equal(original, updated)))
        t1.append(row)
        print('T1', task, diff, flush=True)
        if i == 0:
            first = obs
    if len(t1) != 8 or not all(np.isfinite(r['max_abs_diff']) and r['max_abs_diff'] <= 1.e-6 for r in t1):
        raise RuntimeError('T1 failed: eight full sampled action chunks must match the production baseline')
    graph, state = nnx.split(model)

    @jax.jit
    def audit(parameters, observation):
        current = nnx.merge(graph, parameters)
        obs = preprocess(observation, None)
        raw, _, cache = current.state_prefix(obs)
        spans = camera_slices(obs, raw.shape[1])
        return ({n: raw[:, s] for n, s in spans.items()}, wrist_kv(cache, spans))

    baseline_raw, baseline_wrist = audit(state, first)
    report['T2'] = dict(source=t1[0]['source'], camera_order=list(preprocess(first, None).images),
                        selected=list(WRISTS), lengths={k: v.shape[1] for k,v in baseline_raw.items()},
                        joint_key_shape=list(jax.tree.leaves(baseline_wrist)[0].shape), changes={})
    if report['T2']['joint_key_shape'][2] != sum(report['T2']['lengths'][name] for name in WRISTS):
        raise ValueError('Wrist K/V length disagrees with the vision prefix')
    for name, changed in [('both_wrists', WRISTS), ('head_only', (HEAD,))]:
        # Zero in the policy input space. Check pre-attention identity separately
        # since the VLM contextualizes all camera embeddings jointly.
        obs = first.replace(images={k: jnp.zeros_like(v) if k in changed else v for k,v in first.images.items()})
        raw, wrist = audit(state, obs)
        def maximum(a,b):
            return float(jnp.max(jnp.abs(a.astype(jnp.float32)-b.astype(jnp.float32))))
        raw_diff = {k: maximum(raw[k], baseline_raw[k]) for k in raw}
        after_diff = max(jax.tree.leaves(jax.tree.map(maximum, wrist, baseline_wrist)))
        report['T2']['changes'][name] = dict(raw_camera_max_abs=raw_diff, wrist_kv_max_abs=after_diff)
        print('T2', name, raw_diff, after_diff, flush=True)
        if (any(not np.isfinite(v) or (v > 0) != (k in changed) for k,v in raw_diff.items())
                or not np.isfinite(after_diff) or (name=='both_wrists' and after_diff <= 0)):
            raise ValueError(f'T2 failed for {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = dict(host=socket.gethostname(), device_mask=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  started_utc=datetime.now(timezone.utc).isoformat(), status='FAIL')
    try:
        checks(report)
        report['status'] = 'PASS'
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(args.output)
