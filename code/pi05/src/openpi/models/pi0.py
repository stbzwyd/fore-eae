import dataclasses
import functools
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.lora as _lora
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")

# ck_labels[..., 5]: counterfactual caption kind (0: none); sibling is the expert-followed same-start
# segment whose action chunk is ck_other_actions. Close sibling chunks are excluded from PCC.
CF_KIND_CODES = {
    "arm": 1, "object": 2, "motion": 3, "other_step": 4, "sibling": 5,
    "cf_negative": 6, "sibling_close": 7, "other": 8, "late": 9,
}


def _mean_flow_error(prediction, target, dims=None):
    """Per-sample error; a requested prefix excludes padded action coordinates."""
    if dims is not None:
        if not 1 <= dims <= target.shape[-1]:
            raise ValueError("dims must select a nonempty prefix of the action dimensions")
        prediction, target = prediction[..., :dims], target[..., :dims]
    return jnp.mean(jnp.square(prediction - target), axis=(-1, -2))


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        if config.ck_lora_rank:
            if not config.ck_queries or action_expert_config.lora_configs:
                raise ValueError("ck_lora_rank needs check tokens and an action expert without LoRA.")
            ck_lora = _lora.LoRAConfig(rank=config.ck_lora_rank, alpha=float(config.ck_lora_rank))
            action_expert_config = dataclasses.replace(
                action_expert_config, lora_configs={"attn": ck_lora, "ffn": ck_lora}, lora_token_masked=True
            )
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # EAE foresight head: read-only queries after the action chunk, one per (offset, camera).
        self.fs_offsets = tuple(config.fs_offsets)
        if self.fs_offsets:
            if not config.pi05:
                raise ValueError("EAE foresight queries are implemented for pi05 only.")
            self.fs_cameras = config.fs_cameras
            self.fs_dim = config.fs_dim
            self.fs_reg_w = config.fs_reg_w
            self.fs_nce_w = config.fs_nce_w
            self.fs_nce_temp = config.fs_nce_temp
            self.fs_negatives = tuple(config.fs_negatives)
            self.fs_neg_min_change = config.fs_neg_min_change
            self.fs_gripper_dims = tuple(config.fs_gripper_dims)
            self.fs_real_action_dim = config.fs_real_action_dim
            self.fs_action_conditioned = config.fs_action_conditioned
            if not self.fs_action_conditioned and self.fs_nce_w:
                raise ValueError("Action-agnostic foresight cannot use the action contrastive loss.")
            num_queries = len(self.fs_offsets) * self.fs_cameras
            self.fs_query = nnx.Param(
                0.02 * jax.random.normal(rngs.params(), (num_queries, action_expert_config.width), jnp.float32)
            )
            if config.fs_head_hidden:
                self.fs_hidden = nnx.Linear(action_expert_config.width, config.fs_head_hidden, rngs=rngs)
            self.fs_out = nnx.Linear(config.fs_head_hidden or action_expert_config.width, config.fs_dim, rngs=rngs)
        # Step check tokens: read-only queries after the clean action chunk -> [instruction score, progress, done].
        self.ck_queries = config.ck_queries
        self.ck_pc_w = 0.0
        self.ck_pc_action_dims = config.ck_pc_action_dims
        self.ck_pc_sg_true = config.ck_pc_sg_true
        if self.ck_queries:
            if not config.pi05:
                raise ValueError("Step check tokens are implemented for pi05 only.")
            self.ck_nce_w = config.ck_nce_w
            self.ck_progress_w = config.ck_progress_w
            self.ck_done_w = config.ck_done_w
            self.ck_negatives = tuple(config.ck_negatives)
            self.ck_counterfactual_prompt = config.ck_counterfactual_prompt
            self.ck_pc_w = config.ck_pc_w
            self.ck_pc_ratio = config.ck_pc_ratio
            self.ck_pc_codes = tuple(CF_KIND_CODES[k] for k in config.ck_pc_kinds)
            # chunk perturbations share the foresight settings (Pi0._fs_negatives)
            self.fs_neg_min_change = config.fs_neg_min_change
            self.fs_gripper_dims = tuple(config.fs_gripper_dims)
            self.fs_real_action_dim = config.fs_real_action_dim
            self.ck_query = nnx.Param(
                0.02 * jax.random.normal(rngs.params(), (config.ck_queries, action_expert_config.width), jnp.float32)
            )
            self.ck_out = nnx.Linear(action_expert_config.width, 3, rngs=rngs)
        self.ck_lora = bool(config.ck_lora_rank)
        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation | None,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
        *,
        fs_queries: bool = False,
        ck_queries: bool = False,
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        if fs_queries or ck_queries:
            # foresight / check queries read prefix + actions; action tokens never attend to them
            query = self.fs_query.value if fs_queries else self.ck_query.value
            query_tokens = jnp.broadcast_to(query[None], (action_expert_tokens.shape[0], *query.shape)).astype(
                action_expert_tokens.dtype
            )
            tokens.append(query_tokens)
            input_mask.append(jnp.ones(query_tokens.shape[:2], dtype=jnp.bool_))
            ar_mask += [True] + ([False] * (query_tokens.shape[1] - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        return self.compute_loss_and_metrics(rng, observation, actions, train=train)[0]

    def compute_loss_and_metrics(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        fm_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        metrics = {"fm_loss": jnp.mean(fm_loss)}
        use_fs = bool(self.fs_offsets) and observation.fs_target is not None
        use_ck = bool(self.ck_queries) and observation.ck_labels is not None
        if not use_fs and not use_ck:
            return fm_loss, metrics

        # Prefix keys/values do not depend on the suffix (prefix tokens never attend to it), so the joint pass's
        # cache prefix equals a prefix-only pass and carries gradients back into the VLM.
        prefix_len = prefix_tokens.shape[1]
        prefix_kv = jax.tree.map(lambda x: x[:, :, :prefix_len], kv_cache)
        aux = jnp.zeros(batch_shape, jnp.float32)
        if use_fs:
            fs_aux, fs_metrics = self._fs_loss(rng, observation, actions, prefix_kv, prefix_mask)
            aux, metrics = aux + fs_aux, metrics | fs_metrics
        if use_ck:
            ck_aux, ck_metrics = self._ck_loss(
                rng, observation, actions, prefix_kv, prefix_tokens, prefix_mask, prefix_ar_mask
            )
            aux, metrics = aux + ck_aux, metrics | ck_metrics
            if self.ck_pc_w and observation.ck_cf_tokenized_prompt is not None:
                pc, pc_metrics = self._pc_loss(
                    observation, prefix_tokens, prefix_mask, prefix_ar_mask, suffix_tokens,
                    suffix_mask, suffix_ar_mask, adarms_cond, u_t, fm_loss, v_t=v_t,
                )
                aux, metrics = aux + self.ck_pc_w * pc, metrics | pc_metrics
        return fm_loss + aux[:, None], metrics

    def _fs_loss(self, rng, observation, actions, prefix_kv, prefix_mask):
        """Foresight regression + effect InfoNCE per sample, and metrics."""
        candidates = actions[None]  # (1+n, b, ah, ad)
        negative_valid = None
        if self.fs_negatives:
            negatives, negative_valid = self._fs_negatives(jax.random.fold_in(rng, 7), actions)
            candidates = jnp.concatenate([candidates, negatives], axis=0)
        num_candidates = candidates.shape[0]
        predicted = self._fs_predict(
            jax.tree.map(lambda x: jnp.concatenate([x] * num_candidates, axis=1), prefix_kv),
            jnp.concatenate([prefix_mask] * num_candidates, axis=0),
            candidates.reshape(-1, *actions.shape[1:]),
        ).reshape(num_candidates, *observation.fs_target.shape)

        target = observation.fs_target.astype(jnp.float32)
        valid = observation.fs_valid.astype(jnp.float32)  # (b, k)
        valid_count = jnp.sum(valid, axis=-1)
        error = jnp.mean(jnp.square(predicted - target[None]), axis=(-1, -2))  # (1+n, b, k)
        error = jnp.sum(error * valid[None], axis=-1) / jnp.maximum(valid_count, 1.0)[None]  # (1+n, b)
        has_target = valid_count > 0
        reg_loss = jnp.where(has_target, error[0], 0.0)
        metrics = {"fs_reg": jnp.sum(reg_loss) / jnp.maximum(jnp.sum(has_target), 1)}
        if num_candidates == 1:
            return self.fs_reg_w * reg_loss, metrics

        candidate_valid = jnp.concatenate([jnp.ones_like(negative_valid[:1]), negative_valid], axis=0)
        logits = jnp.where(candidate_valid, -error / self.fs_nce_temp, -1e9)
        use_nce = has_target & jnp.any(negative_valid, axis=0)
        nce_loss = jnp.where(use_nce, -jax.nn.log_softmax(logits, axis=0)[0], 0.0)

        aux = self.fs_reg_w * reg_loss + self.fs_nce_w * nce_loss
        negative_error = jnp.where(negative_valid, error[1:], jnp.inf)
        nce_count = jnp.maximum(jnp.sum(use_nce), 1)
        metrics.update(
            fs_nce=jnp.sum(nce_loss) / nce_count,
            # fraction of samples whose true chunk explains the observed change better than every valid negative
            fs_acc=jnp.sum(use_nce & (error[0] < jnp.min(negative_error, axis=0))) / nce_count,
            fs_neg_valid=jnp.mean(negative_valid),
        )
        return aux, metrics

    def _ck_loss(self, rng, observation, actions, prefix_kv, prefix_tokens, prefix_mask, prefix_ar_mask):
        """Step check losses per sample, and metrics.

        Instruction score: InfoNCE of the true (prompt, chunk) pair against perturbed chunks, the chunk of another
        step of the same demo, and the true chunk under a counterfactual instruction (second prefix pass reusing the
        image embeddings). Progress (sigmoid regression) and step-ends-within-chunk (logistic) only for samples whose
        prompt is a step caption.
        """
        step, progress, done, cf_valid, other_valid = jnp.moveaxis(observation.ck_labels[..., :5].astype(jnp.float32), -1, 0)
        candidates, valid = [actions[None]], [jnp.ones((1, actions.shape[0]), dtype=bool)]
        if self.ck_negatives:
            negatives, negative_valid = self._fs_negatives(jax.random.fold_in(rng, 11), actions, self.ck_negatives)
            candidates.append(negatives)
            valid.append(negative_valid)
        candidates.append(observation.ck_other_actions[None].astype(actions.dtype))
        valid.append((other_valid > 0)[None])
        candidates = jnp.concatenate(candidates, axis=0)  # (n, b, ah, ad)
        num_candidates = candidates.shape[0]
        out = self._ck_predict(
            jax.tree.map(lambda x: jnp.concatenate([x] * num_candidates, axis=1), prefix_kv),
            jnp.concatenate([prefix_mask] * num_candidates, axis=0),
            candidates.reshape(-1, *actions.shape[1:]),
        ).reshape(num_candidates, actions.shape[0], 3)
        scores = out[..., 0]
        if self.ck_counterfactual_prompt and observation.ck_cf_tokenized_prompt is not None:
            language = observation.tokenized_prompt.shape[1]  # the prompt is the last part of the prefix
            cf_tokens = jnp.concatenate(
                [prefix_tokens[:, :-language], self.PaliGemma.llm(observation.ck_cf_tokenized_prompt, method="embed")],
                axis=1,
            )
            cf_mask = jnp.concatenate([prefix_mask[:, :-language], observation.ck_cf_tokenized_prompt_mask], axis=1)
            _, cf_kv = self.PaliGemma.llm(
                [cf_tokens, None], mask=make_attn_mask(cf_mask, prefix_ar_mask), positions=jnp.cumsum(cf_mask, axis=1) - 1
            )
            cf_scores = self._ck_predict(cf_kv, cf_mask, actions)[..., 0]
            scores = jnp.concatenate([scores, cf_scores[None]], axis=0)
            valid.append((cf_valid > 0)[None])
        valid = jnp.concatenate(valid, axis=0)
        logits = jnp.where(valid, scores, -1e9)
        use_nce = jnp.any(valid[1:], axis=0)
        nce_loss = jnp.where(use_nce, -jax.nn.log_softmax(logits, axis=0)[0], 0.0)
        progress_loss = step * jnp.square(jax.nn.sigmoid(out[0, :, 1]) - progress)
        done_loss = -step * (done * jax.nn.log_sigmoid(out[0, :, 2]) + (1 - done) * jax.nn.log_sigmoid(-out[0, :, 2]))
        aux = self.ck_nce_w * nce_loss + self.ck_progress_w * progress_loss + self.ck_done_w * done_loss

        def rate(hit, mask):
            return jnp.sum(hit & mask) / jnp.maximum(jnp.sum(mask), 1)

        nce_count = jnp.maximum(jnp.sum(use_nce), 1)
        step_count = jnp.maximum(jnp.sum(step), 1)
        metrics = {
            "ck_nce": jnp.sum(nce_loss) / nce_count,
            # true pair outscores every valid alternative
            "ck_acc": rate(jnp.all(jnp.where(valid[1:], scores[0] > scores[1:], True), axis=0), use_nce),
            "ck_other_acc": rate(scores[0] > scores[num_candidates - 1], other_valid > 0),
            "ck_progress_mae": jnp.sum(step * jnp.abs(jax.nn.sigmoid(out[0, :, 1]) - progress)) / step_count,
            "ck_done_acc": rate((out[0, :, 2] > 0) == (done > 0.5), step > 0),
            "ck_step_frac": jnp.mean(step),
        }
        if scores.shape[0] > num_candidates:
            metrics["ck_cf_acc"] = rate(scores[0] > scores[-1], cf_valid > 0)
        return aux, metrics

    def _pc_loss(self, observation, prefix_tokens, prefix_mask, prefix_ar_mask, suffix_tokens,
                 suffix_mask, suffix_ar_mask, adarms_cond, u_t, fm_loss, *, v_t=None):
        """Per-sample PCC hinge, reusing the main forward's noisy suffix, time and flow target."""
        language = observation.tokenized_prompt.shape[1]
        cf_tokens = jnp.concatenate(
            [prefix_tokens[:, :-language], self.PaliGemma.llm(observation.ck_cf_tokenized_prompt, method="embed")],
            axis=1,
        )
        cf_mask = jnp.concatenate([prefix_mask[:, :-language], observation.ck_cf_tokenized_prompt_mask], axis=1)
        input_mask = jnp.concatenate([cf_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        (_, cf_suffix_out), _ = self.PaliGemma.llm(
            [cf_tokens, suffix_tokens], mask=make_attn_mask(input_mask, ar_mask),
            positions=jnp.cumsum(input_mask, axis=1) - 1, adarms_cond=[None, adarms_cond],
        )
        v_cf = self.action_out_proj(cf_suffix_out[:, -self.action_horizon :])
        # Default 0 retains the original nested reduction and shared FM graph exactly.
        # A real-coordinate prefix must instead recompute its true error from the main velocity.
        e_true = None if self.ck_pc_action_dims else jnp.mean(fm_loss, axis=-1)
        return self._pc_from_velocities(observation.ck_labels, v_t, v_cf, u_t, e_true=e_true)

    def _pc_from_velocities(self, labels, v_t, v_cf, u_t, *, e_true=None):
        """Production PCC reduction, shared with the real-coordinate invariance test."""
        dims = self.ck_pc_action_dims or None
        e_cf = _mean_flow_error(v_cf, u_t, dims)
        if e_true is None:
            e_true = _mean_flow_error(v_t, u_t, dims)
        labels = labels.astype(jnp.float32)
        kind = labels[:, 5].astype(jnp.int32)
        valid = labels[:, 3] > 0
        valid = valid & functools.reduce(jnp.logical_or, [kind == c for c in self.ck_pc_codes], jnp.zeros_like(valid))
        hinge = jax.nn.relu(
            (1.0 + self.ck_pc_ratio) * (jax.lax.stop_gradient(e_true) if self.ck_pc_sg_true else e_true) - e_cf
        )
        pc = jnp.where(valid, hinge, 0.0)
        log_ratio = jnp.log(jnp.maximum(e_cf, 1e-12)) - jnp.log(jnp.maximum(e_true, 1e-12))
        count = jnp.maximum(jnp.sum(valid), 1)
        metrics = {
            "pc_loss": jnp.sum(pc) / count,
            "pc_frac": jnp.mean(valid),
            "pc_active": jnp.sum(valid & (hinge > 0)) / count,
            "pc_logratio": jnp.sum(jnp.where(valid, log_ratio, 0.0)) / count,
            # Diagnostics expose P2's same-prompt consistency without a second implementation of the loss.
            "pc_e_true": jnp.sum(jnp.where(valid, e_true, 0.0)) / count,
            "pc_e_cf": jnp.sum(jnp.where(valid, e_cf, 0.0)) / count,
        }
        for name in ("arm", "object", "motion", "sibling"):
            mask = valid & (kind == CF_KIND_CODES[name])
            metrics[f"pc_logratio_{name}"] = jnp.sum(jnp.where(mask, log_ratio, 0.0)) / jnp.maximum(jnp.sum(mask), 1)
        return pc, metrics

    def _fs_negatives(
        self, rng: at.KeyArrayLike, actions: _model.Actions, kinds: tuple[str, ...] | None = None
    ) -> tuple[at.Float[at.Array, "n b ah ad"], at.Bool[at.Array, "n b"]]:
        """Structured counterfactual chunks that share the true chunk's starting point but end elsewhere."""
        batch, horizon = actions.shape[:2]
        steps = jnp.arange(horizon)
        negatives = []
        for kind in self.fs_negatives if kinds is None else kinds:
            if kind == "freeze":
                # hold the target reached at a random early step for the rest of the chunk
                stop = jax.random.randint(rng, (batch, 1), 5, horizon // 2 + 1)
                index = jnp.broadcast_to(jnp.minimum(steps[None], stop)[..., None], actions.shape)
                negatives.append(jnp.take_along_axis(actions, index, axis=1))
            elif kind == "stretch":
                # same path executed at half speed
                negatives.append(actions[:, steps // 2])
            elif kind == "gripper_hold":
                dims = jnp.zeros(actions.shape[-1], dtype=bool).at[jnp.array(self.fs_gripper_dims)].set(True)
                negatives.append(jnp.where(dims, actions[:, :1], actions))
            else:
                raise ValueError(f"Unknown foresight negative: {kind}")
        negatives = jnp.stack(negatives, axis=0)
        real = self.fs_real_action_dim
        change = jnp.mean(jnp.square(negatives[..., :real] - actions[None, ..., :real]), axis=(-1, -2))
        return negatives, change > self.fs_neg_min_change

    def _fs_predict(
        self,
        prefix_kv: _gemma.KVCache,
        prefix_mask: at.Bool[at.Array, "b p"],
        actions: _model.Actions,
    ) -> at.Float[at.Array, "b k c d"]:
        """Predict standardized feature change for clean (tau=0) action chunks given a cached prefix."""
        batch = actions.shape[0]
        if not self.fs_action_conditioned:
            actions = jnp.zeros_like(actions)
        hidden = self._query_outputs(prefix_kv, prefix_mask, actions, fs_queries=True)
        if hasattr(self, "fs_hidden"):
            hidden = nnx.gelu(self.fs_hidden(hidden))
        predicted = self.fs_out(hidden).astype(jnp.float32)
        return predicted.reshape(batch, len(self.fs_offsets), self.fs_cameras, self.fs_dim)

    def _ck_predict(
        self,
        prefix_kv: _gemma.KVCache,
        prefix_mask: at.Bool[at.Array, "b p"],
        actions: _model.Actions,
    ) -> at.Float[at.Array, "b 3"]:
        """[instruction score, progress logit, done logit] of clean (tau=0) chunks given a cached prefix."""
        hidden = self._query_outputs(prefix_kv, prefix_mask, actions, ck_queries=True)
        return self.ck_out(jnp.mean(hidden, axis=1)).astype(jnp.float32)

    def _query_outputs(self, prefix_kv, prefix_mask, actions, *, fs_queries=False, ck_queries=False):
        """Action-expert outputs of the read-only query tokens appended after a clean chunk."""
        batch = actions.shape[0]
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            None, actions, jnp.zeros((batch,), dtype=jnp.float32), fs_queries=fs_queries, ck_queries=ck_queries
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        num_queries = (self.fs_query if fs_queries else self.ck_query).value.shape[0]
        lora_mask = None
        if ck_queries and self.ck_lora:  # the check-only LoRA acts on the query tokens, not the chunk's
            lora_mask = [None, jnp.zeros(suffix_mask.shape, jnp.float32).at[:, -num_queries:].set(1.0)]
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=prefix_kv,
            adarms_cond=[None, adarms_cond],
            lora_mask=lora_mask,
        )
        return suffix_out[:, -num_queries:]

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        return self._denoise(observation, prefix_mask, kv_cache, noise, num_steps)

    def _denoise(self, observation, prefix_mask, kv_cache, noise, num_steps):
        """Euler integration of the flow from noise (t=1) to actions (t=0) given a cached prefix."""
        dt = -1.0 / num_steps
        batch_size = noise.shape[0]

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_mask.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    def predict_effects(
        self, observation: _model.Observation, actions: _model.Actions
    ) -> at.Float[at.Array, "b k c d"]:
        """Standardized foresight prediction for given (normalized, model-space) action chunks."""
        observation = _model.preprocess_observation(None, observation, train=False)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        return self._fs_predict(kv_cache, prefix_mask, actions)

    def flow_errors(self, observation, actions, noise, time, dims=None):
        """Analysis-only mean squared flow errors for caller-supplied noise/time; no image augmentation."""
        observation = _model.preprocess_observation(None, observation, train=False)
        t = time[:, None, None]
        x_t, u_t = t * noise + (1 - t) * actions, noise - actions
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=make_attn_mask(input_mask, ar_mask),
            positions=jnp.cumsum(input_mask, axis=1) - 1, adarms_cond=[None, adarms_cond],
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        return _mean_flow_error(v_t, u_t, dims)

    def check_chunks(
        self, observation: _model.Observation, actions: at.Float[at.Array, "b n ah ad"]
    ) -> at.Float[at.Array, "b n 3"]:
        """Step check outputs [instruction score, progress logit, done logit] of n candidate chunks per observation,
        all sharing one prefix pass."""
        observation = _model.preprocess_observation(None, observation, train=False)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        n = actions.shape[1]
        out = self._ck_predict(
            jax.tree.map(lambda x: jnp.repeat(x, n, axis=1), kv_cache),
            jnp.repeat(prefix_mask, n, axis=0),
            actions.reshape(-1, *actions.shape[2:]),
        )
        return out.reshape(actions.shape[0], n, 3)

    def sample_and_check(
        self,
        observation: _model.Observation,
        noise: at.Float[at.Array, "b n ah ad"],
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> tuple[at.Float[at.Array, "b n ah ad"], at.Float[at.Array, "b n 3"]]:
        """Best-of-n support: n chunks per observation from one shared prefix pass, and their step check outputs."""
        observation = _model.preprocess_observation(None, observation, train=False)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        b, n = noise.shape[:2]
        kv_cache = jax.tree.map(lambda x: jnp.repeat(x, n, axis=1), kv_cache)
        prefix_mask = jnp.repeat(prefix_mask, n, axis=0)
        actions = self._denoise(None, prefix_mask, kv_cache, noise.reshape(b * n, *noise.shape[2:]), num_steps)
        if not self.ck_queries:  # candidates only (selection baselines on a model without check tokens)
            return actions.reshape(noise.shape), jnp.zeros((b, n, 3), jnp.float32)
        out = self._ck_predict(kv_cache, prefix_mask, actions)
        return actions.reshape(noise.shape), out.reshape(b, n, 3)
