"""Diagnose BF16 batch-layout effects without changing the score acceptance tolerance."""
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN/'training'))
sys.path.insert(0, str(RUN/'eval'))
import eae_config
eae_config.prepare_imports()
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_module
from openpi.policies import policy_config
from openpi.shared import nnx_utils
from ck_heldout_eval import samples, perturb, P
from eae_launch import atomic
from eae_serve import EaeAdapter, raw_observation


def main():
    root = RUN/'eval/results/ck_heldout'
    output = RUN/'implementation/e5_20261022/validation/readonly_actions_regression/layout.json'
    rows = [json.loads(s) for s in (root/'eval_checkQ_5k_e0.rows.jsonl').read_text().splitlines()]
    _, cfg = eae_config.build_config(variant='check_qlora', exp_name='heldout')
    policy = policy_config.create_trained_policy(cfg, RUN/'checkpoints/pi05_aloha_full_base/checkQ_5k/5000')
    score = nnx_utils.module_jit(policy._model.check_chunks)
    adapter = EaeAdapter(policy, None, False)
    results = []
    for index in np.linspace(0, len(rows)-1, 8, dtype=int):
        row = rows[index]
        path = root/f"e0/{row['task']}/episode{row['episode']:03d}"
        meta = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as archive: data = dict(archive)
        sample = next(s for s in samples(meta, data, cfg.model) if s['frame'] == row['frame'])
        images = [data[c][sample['shot']] for c in ('head', 'left', 'right')]
        state = data['qpos'][sample['frame']]
        actions = sample['chunks'].copy()
        acts = [policy._input_transform(dict(raw_observation(images, state, sample['prompts'][0]), actions=c.copy()))['actions']
                for c in actions]
        negatives, _ = perturb(acts[0], np.random.default_rng(np.random.SeedSequence([meta['seed'], sample['frame'], 1])), cfg.model)
        candidates = np.concatenate([np.stack(acts), negatives]).astype(np.float32)
        prompts = sample['prompts']+[sample['prompts'][0]]*(P-len(sample['prompts']))
        result = {k: row[k] for k in ('task', 'episode', 'frame', 'true')}
        for label, ps, cs in (
            ('reference_b5_n5', prompts, candidates),
            ('repeat_b5_n5', [prompts[0]]*5, np.repeat(candidates[:1], 5, axis=0)),
            ('b1_n5', prompts[:1], candidates),
            ('b5_n1', prompts, candidates[:1]),
            ('b1_n1', prompts[:1], candidates[:1]),
        ):
            inputs = [policy._input_transform(raw_observation(images, state, p)) for p in ps]
            inputs = jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *inputs)
            out = np.asarray(score(model_module.Observation.from_dict(inputs), jnp.asarray(np.broadcast_to(cs, (len(ps), *cs.shape)))))
            result[label] = float(out[0, 0, 0])
        result['adapter'] = float(adapter.predict_action(images, state, prompts[0], actions=actions[:1], op='score')['check'][0, 0])
        results.append(result)
        atomic(output, dict(samples=results, complete=len(results) == 8))
        print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
