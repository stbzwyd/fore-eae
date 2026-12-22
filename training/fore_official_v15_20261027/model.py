"""Official Pi05 near-v15: action-blind future16 prediction -> adaRMS.

This is an explicit simplification, not the old spatial/comparator/3-layer
implementation. The auxiliary predicts frozen-base camera meanpool DELTA;
the FS-only zero-init projection directly conditions the action expert.
"""
import dataclasses
from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models.pi0 import Pi0, make_attn_mask
from openpi.models.pi0_config import Pi0Config
from openpi.models import model as base
from openpi.training import weight_loaders


def future_loss(prediction, target, valid):
    if prediction.shape != target.shape or valid.shape != prediction.shape[:2]:
        raise ValueError('Expected prediction/target[B,1,C,D], valid[B,1]')
    delta = prediction-jax.lax.stop_gradient(target)
    absolute = jnp.abs(delta)
    error = jnp.mean(jnp.where(absolute < 1, .5*delta**2, absolute-.5), axis=(-1, -2))
    valid = valid > 0
    return jnp.sum(jnp.where(valid, error, 0.))/jnp.maximum(jnp.sum(valid), 1)


@dataclasses.dataclass(frozen=True)
class NearV15Config(Pi0Config):
    fore_mode: str = 'FS'
    fore_weight: float = .1

    def __post_init__(self):
        super().__post_init__()
        if (not self.pi05 or self.fore_mode not in ('FM', 'AUX', 'FS') or
                self.fs_offsets != (16,) or self.fs_action_conditioned or
                self.fs_nce_w or self.ck_queries or self.fore_weight < 0):
            raise ValueError('Use plain official Pi05 + action-blind future16, no check/CF losses')

    def create(self, rng):
        return NearV15Pi0(self, rngs=nnx.Rngs(rng))

    def load(self, params, *, remove_extra_params=False):
        if remove_extra_params:
            raise ValueError('Cannot drop trained future-conditioning weights')
        abstract = nnx.eval_shape(self.create, jax.random.key(0))
        graph, state = nnx.split(abstract)
        expected = flax.traverse_util.flatten_dict(state.to_pure_dict(), sep='/')
        loaded = flax.traverse_util.flatten_dict(params, sep='/')
        if set(expected) != set(loaded):
            raise ValueError('Inference requires full trained near-v15 parameter tree')
        for key, value in loaded.items():
            if isinstance(value, jax.ShapeDtypeStruct) or value.shape != expected[key].shape:
                raise ValueError('Missing/non-array/mismatched trained leaf: '+key)
        state.replace_by_pure_dict(params)
        return nnx.merge(graph, state)


@dataclasses.dataclass(frozen=True)
class InitialWeights:
    params_path: str

    def load(self, expected):
        loaded = base.restore_params(self.params_path, restore_type=np.ndarray)
        return weight_loaders._merge_params(loaded, expected,
                                           missing_regex='fs_.*|fore_condition_proj/.*')


class NearV15Pi0(Pi0):
    def __init__(self, config, *, rngs):
        super().__init__(config, rngs)
        self.fore_mode, self.fore_weight = config.fore_mode, config.fore_weight
        self.fore_condition_proj = nnx.Linear(
            config.fs_cameras*config.fs_dim, self.action_in_proj.out_features,
            use_bias=False, kernel_init=nnx.initializers.zeros, rngs=rngs)

    def _prefix(self, obs):
        tokens, mask, ar = self.embed_prefix(obs)
        _, cache = self.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar),
                                     positions=jnp.cumsum(mask, axis=1)-1)
        return mask, cache

    def _future(self, mask, cache):
        count = mask.shape[0]
        if self.fore_mode == 'FM':
            predicted = jnp.zeros((count, 1, self.fs_cameras, self.fs_dim), jnp.float32)
        else:
            # No candidate/GT action enters this prediction, including training.
            predicted = self._fs_predict(cache, mask,
                jnp.zeros((count, self.action_horizon, self.action_dim), jnp.float32))
        delta = self.fore_condition_proj(jax.lax.stop_gradient(predicted.reshape(count, -1)))
        if self.fore_mode != 'FS':
            delta = jnp.zeros_like(delta)
        return predicted, delta

    def _velocity(self, obs, actions, time, mask, cache, delta):
        tokens, valid, ar, condition = self.embed_suffix(obs, actions, time)
        condition = condition+delta.astype(condition.dtype)
        prefix = jnp.broadcast_to(mask[:, None, :], (actions.shape[0], tokens.shape[1], mask.shape[1]))
        attention = jnp.concatenate([prefix, make_attn_mask(valid, ar)], axis=-1)
        positions = jnp.sum(mask, axis=-1)[:, None]+jnp.cumsum(valid, axis=-1)-1
        (_, out), _ = self.PaliGemma.llm([None, tokens], mask=attention,
            positions=positions, kv_cache=cache, adarms_cond=[None, condition])
        return self.action_out_proj(out[:, -self.action_horizon:])

    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        prep, random_noise, random_time = jax.random.split(rng, 3)
        obs = base.preprocess_observation(prep, observation, train=train)
        mask, cache = self._prefix(obs)
        prediction, delta = self._future(mask, cache)
        noise = jax.random.normal(random_noise, actions.shape)
        time = jax.random.beta(random_time, 1.5, 1, actions.shape[:1])*.999+.001
        x = time[:, None, None]*noise+(1-time[:, None, None])*actions
        velocity = self._velocity(obs, x, time, mask, cache, delta)
        fm = jnp.mean((velocity-(noise-actions))**2)
        fore = jnp.asarray(0., jnp.float32)
        copy = jnp.asarray(0., jnp.float32)
        if self.fore_mode != 'FM':
            if observation.fs_target is None or observation.fs_valid is None:
                raise ValueError('Real same-episode future labels required for AUX/FS')
            fore = future_loss(prediction, observation.fs_target, observation.fs_valid)
            copy = future_loss(jnp.zeros_like(prediction), observation.fs_target, observation.fs_valid)
        return fm+(0. if self.fore_mode == 'FM' else self.fore_weight)*fore, dict(
            fm_loss=fm, fore_loss=fore, fore_copy_loss=copy,
            fore_condition_l2=jnp.mean(jnp.linalg.norm(delta, axis=-1)))

    def compute_loss(self, *args, **kwargs):
        return self.compute_loss_and_metrics(*args, **kwargs)[0]

    def _denoise(self, observation, prefix_mask, kv_cache, noise, num_steps):
        _, delta = self._future(prefix_mask, kv_cache)
        dt = -1./num_steps
        def step(carry):
            x, time = carry
            velocity = self._velocity(observation, x, jnp.broadcast_to(time, (x.shape[0],)),
                                      prefix_mask, kv_cache, delta)
            return x+dt*velocity, time+dt
        return jax.lax.while_loop(lambda carry: carry[1] >= -dt/2, step, (noise, 1.))[0]

    def flow_errors(self, observation, actions, noise, time, dims=None):
        obs = base.preprocess_observation(None, observation, train=False)
        mask, cache = self._prefix(obs); _, delta = self._future(mask, cache)
        x = time[:, None, None]*noise+(1-time[:, None, None])*actions
        error = self._velocity(obs, x, time, mask, cache, delta)-(noise-actions)
        return jnp.mean(error[..., :dims]**2 if dims else error**2, axis=(-1, -2))
