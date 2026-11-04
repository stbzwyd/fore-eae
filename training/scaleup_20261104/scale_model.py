"""Matched pure-FM models: raw prefix versus the frozen 32+32 query interface.

Keep ck_queries=4 as the existing step-caption DATA switch. Neither model calls
the check head, and neither trains a check objective. No historical FM weights
are substituted for this newly trained raw-prefix control.
"""
import dataclasses
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training/craft_20261101_objective_fix'))
from craft_objective_model_20261101 import CraftObjectiveFixConfig
from craft_model_20261031 import preprocess
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import pi0


@dataclasses.dataclass(frozen=True)
class ScaleModelConfig(CraftObjectiveFixConfig):
    scale_interface: str = 'bottleneck'

    def __post_init__(self):
        super().__post_init__()
        if self.scale_interface not in ('raw_prefix', 'bottleneck'):
            raise ValueError(self.scale_interface)
        if not self.craft_fm_only:
            raise ValueError('The scale-up comparison uses FM only in both arms')

    def create(self, rng):
        if self.scale_interface == 'raw_prefix':
            return PlainFMPi0(self, rngs=nnx.Rngs(rng))
        return super().create(rng)


class PlainFMPi0(pi0.Pi0):
    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        # Match the bottleneck's four-way split, augmentation, noise, beta time
        # and full 32D reduction exactly. The fourth key is unused in FM-only.
        prng, nrng, trng, _ = jax.random.split(rng, 4)
        obs = preprocess(observation, prng, train)
        noise = jax.random.normal(nrng, actions.shape)
        time = jax.random.beta(trng, 1.5, 1, actions.shape[:-2])*.999+.001
        x = time[:, None, None]*noise + (1-time[:, None, None])*actions
        target = noise-actions
        # Ordinary pi0.5 prefix -> action suffix. embed_suffix defaults do NOT
        # add fs/check queries. Do not call native compute_loss: ck_labels would
        # activate an auxiliary branch even if its scalar weights were zero.
        prefix, pmask, par = self.embed_prefix(obs)
        suffix, smask, sar, cond = self.embed_suffix(obs, x, time)
        mask = jnp.concatenate([pmask, smask], axis=1)
        ar = jnp.concatenate([par, sar], axis=0)
        (_, output), _ = self.PaliGemma.llm(
            [prefix, suffix], mask=pi0.make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, axis=1)-1, adarms_cond=[None, cond])
        velocity = self.action_out_proj(output[:, -self.action_horizon:])
        loss = jnp.mean(jnp.square(velocity-target), axis=-1)
        return loss, {'fm_loss': jnp.mean(loss)}

    def compute_loss(self, rng, observation, actions, *, train=False):
        return self.compute_loss_and_metrics(rng, observation, actions, train=train)[0]

    def sample_and_check(self, observation, noise, *, num_steps=10):
        # E0's --select first API: sample the ordinary action path, never invoke
        # the dormant/untrained check head. The zeros are interface metadata.
        b, n = noise.shape[:2]
        obs = jax.tree.map(lambda z: jnp.repeat(z, n, axis=0), observation)
        actions = self.sample_actions(jax.random.key(0), obs, num_steps=num_steps,
                                      noise=noise.reshape(b*n, *noise.shape[2:]))
        return actions.reshape(noise.shape), jnp.zeros((b, n, 3), jnp.float32)

    def check_chunks(self, *args, **kwargs):
        raise NotImplementedError('Pure FM has no trained checker; use select=first')
