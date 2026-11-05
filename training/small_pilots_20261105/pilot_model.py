"""M2: one instruction-visible prefix encoding, 64 query-only action inputs.

Keep the original two 32-query parameter leaves and their initialization. They
are concatenated BEFORE encoding: both halves see exactly the same instruction,
images and proprioception. The split of the resulting cache is only an adapter
to the existing action suffix; it is not a semantic separation.
"""
import dataclasses
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training/craft_20261101_objective_fix'))
from craft_objective_model_20261101 import CraftObjectiveFixConfig, CraftObjectiveFixPi0
from craft_model_20261031 import preprocess
import flax.nnx as nnx
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class CompressionOnlyConfig(CraftObjectiveFixConfig):
    def __post_init__(self):
        super().__post_init__()
        if not self.craft_fm_only:
            raise ValueError('M2 pilot uses the same FM-only objective')
        if (self.craft_skill_queries, self.craft_state_queries) != (32, 32):
            raise ValueError('M2 keeps the original 64 queries and parameter tree')

    def create(self, rng):
        return CompressionOnlyPi0(self, rngs=nnx.Rngs(rng))


class CompressionOnlyPi0(CraftObjectiveFixPi0):
    def _prepare(self, obs, rng=None, train=False):
        obs = preprocess(obs, rng, train)
        queries = jnp.concatenate([self.craft_skill.value, self.craft_state.value], axis=0)
        # The inherited encoder evaluates prefix then cached query tokens. It
        # encodes the VLM prefix once, rather than a text and a no-text branch.
        cache, next_position = self._query_kv(obs, queries, text=True)
        first = jax.tree.map(lambda value: value[:, :, :32], cache)
        second = jax.tree.map(lambda value: value[:, :, 32:64], cache)
        return obs, first, second, next_position
