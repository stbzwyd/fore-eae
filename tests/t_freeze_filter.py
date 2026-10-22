#!/usr/bin/env python3
"""F1: the Stage A freeze filter leaves exactly the top-level fs_*/ck_* parameters (and, with ck_lora_rank, the action
expert's check-only LoRA) trainable (abstract model, no GPU)."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'training'))
import eae_config  # noqa: E402

eae_config.prepare_imports()
import flax.nnx as nnx  # noqa: E402
import flax.traverse_util  # noqa: E402
import jax  # noqa: E402

results = {}
for variant in ('check', 'check_qlora', 'eae', 'eae_mlp', 'agnostic_mlp'):
    if variant not in eae_config.VARIANTS: continue
    _, cfg = eae_config.build_config(variant=variant, exp_name='t', stage='A')
    model = nnx.eval_shape(lambda: cfg.model.create(jax.random.key(0)))
    trainable = sorted('/'.join(map(str, p)) for p in flax.traverse_util.flatten_dict(nnx.state(model, cfg.trainable_filter).to_pure_dict()))
    lora = [p for p in trainable if p.startswith('PaliGemma/llm/layers/') and 'lora' in p.split('/')[-1]]
    bad = [p for p in trainable if p.split('/')[0][:3] not in ('fs_', 'ck_') and p not in lora]
    # q/kv/attn_vec einsums and the MLP (gating + linear) of the action expert (suffix _1), a and b each
    lora_ok = len(lora) == 10 and all('_1/' in p for p in lora) if cfg.model.ck_lora_rank else not lora
    results[variant] = dict(passed=bool(trainable) and not bad and lora_ok, trainable=trainable, outside_heads=bad)
    print(variant, 'PASS' if results[variant]['passed'] else 'FAIL', trainable, bad, flush=True)
(Path(__file__).with_name('t_freeze_filter_results.json')).write_text(json.dumps(results, indent=2)+'\n')
