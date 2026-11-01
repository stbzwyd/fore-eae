"""NEW train-state/runtime for frozen-reference instruction-swap preference."""
import dataclasses
from flax import struct
from flax import nnx
import jax
import jax.numpy as jnp

from openpi.training.utils import TrainState
from policy_endpoint import coupled_observations, predict_velocity
from paired_runtime import PairStream, AugmentedLoader
from swapped_preference_20261027 import masked_fm_error, anchored_preference


@struct.dataclass
class PreferenceTrainState(TrainState):
    reference_params: object = None


def add_reference_state(state, state_sharding):
    # An actual separate device allocation is necessary because the whole train
    # state is donated on each update. Keep the reference on the same shards.
    # device_put(..., may_alias=False) still aliases on the installed CPU JAX
    # backend when source/destination sharding is equal; Array.copy is explicit.
    reference = jax.tree.map(lambda x: x.copy(), state.params)
    values = {f.name: getattr(state, f.name) for f in dataclasses.fields(TrainState)}
    shards = {f.name: getattr(state_sharding, f.name) for f in dataclasses.fields(TrainState)}
    return (PreferenceTrainState(**values, reference_params=reference),
            PreferenceTrainState(**shards, reference_params=state_sharding.params))


def auxiliary_loss(model, reference, batch, rng, *, beta=1., preference_weight=.1, winner_sft_weight=.1):
    oa, aa, ob, ab, valid = batch
    prep_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    a, b = coupled_observations(oa, ob, prep_rng, train=True)
    noise = jax.random.normal(noise_rng, aa.shape)
    time = jax.random.beta(time_rng, 1.5, 1, aa.shape[:1])*.999+.001
    t = time[:, None, None]
    xa, xb = t*noise+(1-t)*aa, t*noise+(1-t)*ab
    ua, ub = noise-aa, noise-ab

    def errors(policy, frozen):
        def error(obs, x, target):
            velocity = predict_velocity(policy, obs, x, time)
            if frozen:
                velocity = jax.lax.stop_gradient(velocity)
            return masked_fm_error(velocity, target, valid)
        # cA: aA wins/aB loses; cB: aB wins/aA loses.
        return (jnp.stack([error(a, xa, ua), error(b, xb, ub)]),
                jnp.stack([error(a, xb, ub), error(b, xa, ua)]))

    winner, loser = errors(model, False)
    ref_winner, ref_loser = errors(reference, True)
    return anchored_preference(winner, loser, ref_winner, ref_loser,
                               jnp.any(valid, axis=-1), beta=beta,
                               preference_weight=preference_weight,
                               winner_sft_weight=winner_sft_weight)


def install(train_module, *, pack, pair_batch_size, trace_dir, beta=1.,
            preference_weight=.1, winner_sft_weight=.1):
    original_create = train_module._data_loader.create_data_loader
    def create(config, **kwargs):
        original = original_create(config, **kwargs)
        stream = PairStream(pack, original.data_config(), pair_batch_size,
                            config.seed+23017, kwargs.get('sharding'), trace_dir)
        return AugmentedLoader(original, stream)
    train_module._data_loader.create_data_loader = create
    original_init = train_module.init_train_state
    def initialize(config, init_rng, mesh, *, resume):
        if resume:
            raise ValueError('E4 exploratory launcher uses fresh B0 initialization only')
        return add_reference_state(*original_init(config, init_rng, mesh, resume=False))
    train_module.init_train_state = initialize
    optax, nnx_utils = train_module.optax, train_module.nnx_utils

    def step(config, rng, state, batch):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        reference = nnx.merge(state.model_def, state.reference_params)
        reference.eval()
        def objective(policy):
            observation, actions = batch['main']
            key = jax.random.fold_in(rng, state.step)
            ordinary, metrics = policy.compute_loss_and_metrics(key, observation, actions, train=True)
            aux, extra = auxiliary_loss(policy, reference, batch['pair'],
                                       jax.random.fold_in(key, 43027), beta=beta,
                                       preference_weight=preference_weight,
                                       winner_sft_weight=winner_sft_weight)
            return jnp.mean(ordinary)+aux, dict(metrics, **extra, pref_aux_loss=aux)
        (loss, metrics), grads = nnx.value_and_grad(
            objective, argnums=nnx.DiffState(0, config.trainable_filter), has_aux=True)(model)
        params = state.params.filter(config.trainable_filter)
        updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
        nnx.update(model, optax.apply_updates(params, updates))
        new_params = nnx.state(model)
        updated = dataclasses.replace(state, step=state.step+1, params=new_params,
                                      opt_state=new_opt_state)
        if state.ema_decay is not None:
            updated = dataclasses.replace(updated, ema_params=jax.tree.map(
                lambda old, new: state.ema_decay*old+(1-state.ema_decay)*new,
                state.ema_params, new_params))
        kernels = nnx.state(model, nnx.All(nnx.Param,
            nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
            lambda _, x: x.value.ndim > 1))
        return updated, dict(loss=loss, grad_norm=optax.global_norm(grads),
                             param_norm=optax.global_norm(kernels), **metrics)
    train_module.train_step = step
