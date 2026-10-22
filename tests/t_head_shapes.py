#!/usr/bin/env python3
"""Abstract (CPU, no weights) shape/trace check of the foresight variants: init, loss+grads, predict_effects."""
import dataclasses
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config  # noqa: E402

eae_config.prepare_imports()

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

for variant in sys.argv[1:] or ["eae", "eae_mlp", "agnostic_mlp"]:
    _, cfg = eae_config.build_config(variant=variant, exp_name="t")
    model_cfg = cfg.model
    model = nnx.eval_shape(lambda: model_cfg.create(jax.random.key(1)))
    obs, actions = model_cfg.inputs_spec(batch_size=2)
    graphdef, state = nnx.split(model)

    def loss(state, obs, actions):
        m = nnx.merge(graphdef, state)
        out, _ = m.compute_loss_and_metrics(jax.random.key(0), obs, actions, train=True)
        return jnp.mean(out)

    grads = jax.eval_shape(jax.grad(loss), state, obs, actions)
    flat = flax.traverse_util.flatten_dict(grads.to_pure_dict(), sep="/")
    fs = {k: v.shape for k, v in flat.items() if "fs_" in k}
    print(variant, fs, flush=True)
