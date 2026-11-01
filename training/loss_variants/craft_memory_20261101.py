"""Memory-equivalent CRAFT implementation; original source/failed run retained.

The model, random draws, batch size, losses and gradient stops are unchanged.
Whole-prefix rematerialization bounds activation lifetimes; a scan reuses the
candidate backward buffers. Checkpoint trees and inference semantics are shared.
"""
import dataclasses
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from craft_model_20261031 import CraftPi0, CraftPi0Config, BASE_FIELDS, base_model, preprocess, masked_mse

@dataclasses.dataclass(frozen=True)
class CraftMemoryConfig(CraftPi0Config):
    def create(self, rng):
        return CraftMemoryPi0(self, rngs=nnx.Rngs(rng))

class CraftMemoryPi0(CraftPi0):
    def _query_kv(self, obs, queries, *, text=True, return_hidden=False):
        graph, params = nnx.split(self)
        def encode(parameters, observation, query):
            model = nnx.merge(graph, parameters)
            return CraftPi0._query_kv(model, observation, query,
                                     text=text, return_hidden=return_hidden)
        return jax.checkpoint(encode)(params, obs, queries)

    def _auxiliary(self, rng, obs, actions, state_kv, x, t, u, *, train=False):
        cfg = self.craft_config
        k = min(cfg.craft_aux_samples, actions.shape[0])
        idx = jnp.argsort(-obs.craft_valid, stable=True)[:k]
        a = jax.tree.map(lambda z: z[idx], obs)
        action, x, t, u = actions[idx], x[idx], t[idx], u[idx]
        sg = jax.lax.stop_gradient
        state = jax.tree.map(lambda z: sg(z[:, idx]), state_kv)
        prng, rrng, nrng, trng = jax.random.split(rng, 4)
        p = a.replace(images=a.craft_pos_images, image_masks=a.craft_pos_image_masks,
                      state=a.craft_pos_state, tokenized_prompt=a.craft_pos_tokenized_prompt,
                      tokenized_prompt_mask=a.craft_pos_tokenized_prompt_mask)
        p = preprocess(p, prng, train)
        # A scan accumulates shared-parameter gradients serially instead of
        # materializing four independently unrolled 3B backward branches.
        candidate_obs = [p] + [a.replace(
            tokenized_prompt=a.craft_neg_tokenized_prompt[:, n],
            tokenized_prompt_mask=a.craft_neg_tokenized_prompt_mask[:, n]) for n in range(3)]
        candidate_obs = [base_model.Observation(**{k: getattr(o, k) for k in BASE_FIELDS})
                         for o in candidate_obs]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *candidate_obs)
        sigma = 1+jnp.mean(jnp.square(action), axis=(-1, -2))
        graph, params = nnx.split(self)
        def candidate_body(carry, observation):
            model = nnx.merge(graph, params)
            kv, position = model._query_kv(observation, model.craft_skill.value)
            velocity = model._velocity(a, kv, state, x, t, position)
            score = -jnp.mean(jnp.square(velocity-u), axis=(-1, -2))/sigma
            return carry, (score, kv, position)
        _, (scores, candidate_kv, candidate_pos) = jax.lax.scan(
            jax.checkpoint(candidate_body, prevent_cse=False), None, stacked)
        scores = jnp.swapaxes(scores, 0, 1)
        candidates = [(jax.tree.map(lambda z: z[n], candidate_kv), candidate_pos[n])
                      for n in range(4)]
        valid = jnp.concatenate([jnp.ones((k, 1), bool), a.craft_neg_valid.astype(bool)], axis=1)
        logits = jnp.where(valid, scores/cfg.craft_tau, -jnp.inf)
        skill_loss = -jax.nn.log_softmax(logits, axis=1)[:, 0]
        skill_valid = a.craft_valid*(jnp.sum(a.craft_neg_valid, axis=1) > 0)
        skill_loss *= skill_valid

        graph, params = nnx.split(self)
        frozen = nnx.merge(graph, jax.tree.map(sg, params))
        r = a.replace(images=a.craft_ref_images, image_masks=a.craft_ref_image_masks,
                      state=a.craft_ref_state,
                      craft_state_tokenized_prompt=a.craft_ref_state_tokenized_prompt,
                      craft_state_tokenized_prompt_mask=a.craft_ref_state_tokenized_prompt_mask)
        r = preprocess(r, rrng, train)
        reference_state, _ = self._query_kv(r, self.craft_state.value, text=False)
        reference_state = jax.tree.map(sg, reference_state)
        # Candidate dimension follows layer and batch dimensions in every KV leaf.
        neg_kv = jax.tree.map(lambda *zs: jnp.stack(zs, axis=2), *[v[0] for v in candidates[1:]])
        cf = jnp.clip(a.craft_cf_index, 0, 2)
        chosen = jax.tree.map(lambda z: jax.vmap(lambda v, i: v[:, i], in_axes=(1, 0), out_axes=1)(z, cf), neg_kv)
        neg_positions = jnp.stack([v[1] for v in candidates[1:]], axis=1)
        pos = jnp.take_along_axis(neg_positions, cf[:, None], axis=1)[:, 0]
        nr = jax.random.normal(nrng, a.craft_ref_actions.shape)
        tr = jax.random.beta(trng, 1.5, 1, (k,))*.999+.001
        xr = tr[:, None, None]*nr+(1-tr[:, None, None])*a.craft_ref_actions
        ur = nr-a.craft_ref_actions
        vc = frozen._velocity(r, chosen, reference_state, xr, tr, pos)
        change = masked_mse(vc, ur, a.craft_ref_tmask)*a.craft_ref_valid*a.craft_valid
        pres = a.replace(tokenized_prompt=a.craft_pres_tokenized_prompt,
                         tokenized_prompt_mask=a.craft_pres_tokenized_prompt_mask)
        pres_kv, pres_pos = self._query_kv(pres, self.craft_skill.value)
        vp = frozen._velocity(a, pres_kv, state, x, t, pres_pos)
        preserve = masked_mse(vp, u, a.craft_anchor_tmask)*a.craft_valid
        aux = cfg.craft_beta*skill_loss + cfg.craft_gamma*(change+preserve)
        scattered = jnp.zeros((actions.shape[0],)).at[idx].set(aux)*(actions.shape[0]/k)
        metrics = dict(craft_skill=jnp.mean(skill_loss), craft_change=jnp.mean(change), craft_pres=jnp.mean(preserve),
                       craft_valid=jnp.mean(obs.craft_valid), craft_aux_valid=jnp.mean(a.craft_valid),
                       craft_skill_acc=jnp.sum((jnp.argmax(logits, axis=1)==0)*skill_valid)/jnp.maximum(jnp.sum(skill_valid), 1),
                       craft_ref_exact=jnp.mean(a.craft_ref_match==1), craft_ref_arm_verb=jnp.mean(a.craft_ref_match==2))
        for n, kind in enumerate(['motion', 'arm', 'object']):
            metrics['craft_neg_'+kind] = jnp.mean(a.craft_neg_valid[:, n]*a.craft_valid)
        return scattered, metrics

