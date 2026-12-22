"""Same native optimizer/EMA step, plus finite gradient telemetry for new modules."""
import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from openpi.shared import nnx_utils


def step(config, rng, state, batch):
    model = nnx.merge(state.model_def, state.params); model.train()
    def objective(policy):
        value, metrics = policy.compute_loss_and_metrics(
            jax.random.fold_in(rng, state.step), *batch, train=True)
        return jnp.mean(value), metrics
    (loss, metrics), grads = nnx.value_and_grad(objective,
        argnums=nnx.DiffState(0, config.trainable_filter), has_aux=True)(model)
    updates, opt_state = state.tx.update(grads, state.opt_state, state.params.filter(config.trainable_filter))
    nnx.update(model, optax.apply_updates(state.params.filter(config.trainable_filter), updates))
    params = nnx.state(model)
    result = dataclasses.replace(state, step=state.step+1, params=params, opt_state=opt_state)
    if state.ema_decay is not None:
        result = dataclasses.replace(result, ema_params=jax.tree.map(
            lambda old, new: state.ema_decay*old+(1-state.ema_decay)*new,
            state.ema_params, params))
    kernels = nnx.state(model, nnx.All(nnx.Param,
        nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
        lambda _, v: v.value.ndim > 1))
    return result, dict(metrics, loss=loss, grad_norm=optax.global_norm(grads),
        param_norm=optax.global_norm(kernels),
        forecast_head_grad_norm=optax.global_norm(grads.filter(nnx_utils.PathRegex('fs_.*'))),
        fore_condition_grad_norm=optax.global_norm(grads.filter(nnx_utils.PathRegex('fore_condition_proj/.*'))))
