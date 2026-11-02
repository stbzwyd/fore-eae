"""Per-leaf device-side finite checks around the unchanged CRAFT GPU update.

Only a Boolean vector and ordinary scalar metrics leave the device. The loss,
gradients, Adam update and EMA retain their existing arithmetic. This module
does not repair/sanitize a nonfinite tensor: the first bad update is preserved
as a diagnostic receipt and the host raises before another training step.
"""
import dataclasses
import datetime
import functools
import json
import os
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.shared import nnx_utils
from craft_serial_grad_20261101 import loss_and_grad

VECTOR_KEY = '_craft_leaf_finite'


def finite_vector(groups):
    """Return static leaf descriptions and one on-device Boolean per leaf."""
    rows, flags = [], []
    for group, tree in groups:
        leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
        for path, value in leaves:
            if not hasattr(value, 'dtype'):
                raise TypeError('Non-array train leaf: '+group+jax.tree_util.keystr(path))
            rows.append(dict(group=group, path=jax.tree_util.keystr(path),
                             dtype=str(value.dtype), shape=list(value.shape)))
            flags.append(jnp.all(jnp.isfinite(value)))
    return rows, jnp.stack(flags) if flags else jnp.ones((0,), dtype=bool)


def make_train_step(registry):
    def train_step(config, rng, state, batch):
        observation, actions = batch
        train_rng = jax.random.fold_in(rng, state.step)
        if config.model.craft_fm_only:
            model = nnx.merge(state.model_def, state.params)
            model.train()
            def objective(model):
                losses, metrics = model.compute_loss_and_metrics(
                    train_rng, observation, actions, train=True)
                return jnp.mean(losses), metrics
            (loss, metrics), grads = nnx.value_and_grad(
                objective, argnums=nnx.DiffState(0, config.trainable_filter),
                has_aux=True)(model)
        else:
            (loss, metrics), grads = loss_and_grad(
                config, train_rng, state.model_def, state.params, observation, actions)
        params = state.params.filter(config.trainable_filter)
        updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        model = nnx.merge(state.model_def, state.params)
        model.train()
        nnx.update(model, new_params)
        new_params = nnx.state(model)
        new_state = dataclasses.replace(
            state, step=state.step+1, params=new_params, opt_state=new_opt_state)
        if state.ema_decay is not None:
            new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
                lambda old, new: state.ema_decay*old+(1-state.ema_decay)*new,
                state.ema_params, new_params))
        rows, finite = finite_vector([
            ('params_before', state.params), ('opt_state_before', state.opt_state),
            ('ema_before', state.ema_params), ('grads', grads), ('updates', updates),
            ('opt_state_after', new_opt_state), ('params_after', new_params),
            ('ema_after', new_state.ema_params)])
        if registry and registry['leaves'] != rows:
            raise ValueError('Leaf schema changed within one trainer process')
        registry['leaves'] = rows
        kernel_params = nnx.state(model, nnx.All(nnx.Param,
            nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
            lambda _, x: x.value.ndim > 1))
        return new_state, dict(loss=loss, grad_norm=optax.global_norm(grads),
            param_norm=optax.global_norm(kernel_params), **metrics, **{VECTOR_KEY: finite})
    return train_step


def atomic(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+'.'+str(os.getpid())+'.pending')
    with pending.open('w') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    pending.replace(path)


def record_step(path, step, raw_info, registry):
    flags = np.asarray(raw_info[VECTOR_KEY], dtype=bool)
    rows = registry['leaves']
    if flags.ndim != 1 or len(flags) != len(rows):
        raise ValueError('Leaf diagnostics/schema length mismatch')
    metrics = {k:float(v) for k,v in raw_info.items() if k != VECTOR_KEY}
    metric_bad = {k:str(v) for k,v in metrics.items() if not np.isfinite(v)}
    bad = [dict(index=int(i), **rows[i]) for i in np.flatnonzero(~flags)]
    record = dict(step=int(step), finite=not bad and not metric_bad,
        metrics={k:(v if np.isfinite(v) else str(v)) for k,v in metrics.items()},
        checked_leaves=len(rows), groups=list(dict.fromkeys(r['group'] for r in rows)),
        first_nonfinite_leaf=bad[0] if bad else None,
        nonfinite_leaves=bad, nonfinite_metrics=metric_bad,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    schema = path.with_name('LEAF_SCHEMA.json')
    if not schema.exists():
        atomic(schema, dict(leaves=rows, ordering='update-inputs, grads, updates, optimizer, parameters, EMA'))
    if record['finite']:
        atomic(path, record)
    else:
        atomic(path.with_name('NONFINITE_LEAVES_STEP_'+str(step)+'.json'), record)
        first = record['first_nonfinite_leaf']
        detail = (first['group']+first['path']) if first else 'scalar metric only'
        raise FloatingPointError(f'CRAFT NEEDS_ATTENTION step {step}: first nonfinite {detail}')
    return metrics


def install(trainer):
    """Call after the existing serial/progress adapters; no source mutation."""
    path = Path(os.environ['CRAFT_PROGRESS_PATH'])
    registry = {}
    target = make_train_step(registry)
    trainer.train_step = target
    base = trainer.jax
    class Proxy:
        def __getattr__(self, name): return getattr(base, name)
        def jit(self, fn, *args, **kwargs):
            compiled = base.jit(fn, *args, **kwargs)
            if not (isinstance(fn, functools.partial) and fn.func is target):
                return compiled
            def guarded(*args, **kwargs):
                state, info = compiled(*args, **kwargs)
                host_info = jax.device_get(info)
                record_step(path, int(jax.device_get(state.step)), host_info, registry)
                return state, {k:v for k,v in info.items() if k != VECTOR_KEY}
            return guarded
    trainer.jax = Proxy()
    trainer._craft_leaf_registry = registry
    return trainer
