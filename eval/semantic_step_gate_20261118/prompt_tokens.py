"""Replay the server-side text transform from the first three finished goalstep rollouts."""
import copy
from functools import cache
import sys

import numpy as np
from suite import E, NATIVE, OUT, atomic, now, read, sha

sys.path.insert(0, str(E / 'training'))
sys.path.insert(0, str(E / 'training/scaleup_20261104'))
sys.path.insert(0, str(NATIVE))
import eae_config
import serve_scale
from official_adapter import observation
from openpi import transforms
from openpi.training.checkpoints import load_norm_stats
from pathlib import Path


@cache
def serving_transforms(checkpoint, interface):
    original = eae_config.build_config
    try:
        serve_scale.install(interface)
        _, config = eae_config.build_config(variant='check', exp_name='historical50_repeat')
    finally:
        eae_config.build_config = original
    data = config.data.create(config.assets_dirs, config.model)
    assets = Path(checkpoint) / 'assets'
    norms = load_norm_stats(assets, data.asset_id)
    sequence = [transforms.InjectDefaultPrompt(None), *data.data_transforms.inputs,
                transforms.Normalize(norms, use_quantiles=data.use_quantile_norm),
                *data.model_transforms.inputs]
    index = next(i for i, t in enumerate(sequence) if isinstance(t, transforms.TokenizePrompt))
    tokenize = sequence[index]
    assert tokenize.discrete_state_input
    return transforms.compose(sequence[:index]), tokenize, sha(assets/data.asset_id/'norm_stats.json')


def inspect_episode(path, row):
    prepare, tokenize, norm_hash = serving_transforms(row['checkpoint'], row['interface'])
    folder = path.parent
    assert norm_hash == read(folder.parents[2]/'server_ready.json')['metadata']['norm_stats_sha256']
    with np.load(folder/'first_inputs.npz', allow_pickle=False) as first:
        images = [first[f'image_{i}'] for i in range(3)]
        first_state = first['policy_state']
    with np.load(folder/'trajectory.npz', allow_pickle=False) as trajectory:
        states = trajectory['states']
    np.testing.assert_array_equal(first_state, states[0])
    limit = tokenize.tokenizer._max_len
    unpadded = copy.copy(tokenize.tokenizer)
    unpadded._max_len = 2048
    counts = []
    for call in row['calls']:
        command = call['command_index']
        prompt = call['instruction']
        inputs = prepare(observation(images, states[command], prompt))
        # Images do not participate in either tokenizer. All state and prompt
        # inputs are the actual per-call values, including during immediate replans.
        assert inputs['state'].shape == (14,)
        ids, mask = unpadded.tokenize(inputs['prompt'], inputs['state'])
        delivered = tokenize(inputs)
        delivered_ids, delivered_mask = delivered['tokenized_prompt'], delivered['tokenized_prompt_mask']
        length, effective = int(sum(mask)), int(sum(delivered_mask))
        assert length < unpadded._max_len
        assert len(delivered_ids) == limit and effective == min(length, limit)
        np.testing.assert_array_equal(delivered_ids[delivered_mask], ids[:effective])
        counts.append(dict(command=command, normalized_state_dimensions=14, length=length,
                           effective=effective, limit=limit, truncated=length>limit))
    return dict(model=row['model'], task=row['task'], episode=row['episode'], seed=row['seed'],
                finished_utc=row['finished_utc'], source=str(path), checkpoint=row['checkpoint'],
                normalization_sha256=norm_hash, calls=counts)


def main():
    files = (OUT/'runs/goalstep').glob('*/*/episodes/*/episode*/result.json')
    finished = [(read(p), p) for p in files]
    first = sorted(((r, p) for r,p in finished if r.get('complete')), key=lambda pair:pair[0]['finished_utc'])[:3]
    if len(first) != 3:
        raise ValueError('Need three complete rollouts')
    rows = [inspect_episode(path, row) for row,path in first]
    atomic(OUT/'PROMPT_TOKENS_FIRST3.json', dict(utc=now(), protocol='server_input_transforms_cpu_replay',
           selection='First 3 completed goalstep rollouts ordered by finished_utc; every recorded policy call',
           episodes=rows))
    print([[c['length'] for c in r['calls']] for r in rows])


if __name__ == '__main__':
    main()
