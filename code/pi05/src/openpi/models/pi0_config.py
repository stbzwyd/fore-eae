import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # EAE (effect-aware action expert). Empty offsets disable it and leave the model identical to upstream.
    # Read-only query tokens appended after the clean action chunk predict the standardized change of frozen
    # base-SigLIP features k steps later, for every (offset, camera) pair.
    fs_offsets: tuple[int, ...] = ()
    fs_cameras: int = 3
    fs_dim: int = 2048
    fs_reg_w: float = 0.1
    fs_nce_w: float = 0.1
    fs_nce_temp: float = 0.1
    # Perturbation types used as InfoNCE negatives; see Pi0._fs_negatives.
    fs_negatives: tuple[str, ...] = ("freeze", "stretch", "gripper_hold")
    # Negatives whose mean squared action change (normalized space) is below this are masked out.
    fs_neg_min_change: float = 1e-3
    # Gripper dimensions (absolute, not delta) in the 32-d padded action vector.
    fs_gripper_dims: tuple[int, ...] = (6, 13)
    # Real (unpadded) action dimensions used to measure perturbation size.
    fs_real_action_dim: int = 14
    # False gives the action-agnostic future-prediction baseline: queries see a zero chunk instead of the actions.
    fs_action_conditioned: bool = True
    # Hidden width of a GELU MLP between query outputs and the feature prediction (0: a single linear layer).
    fs_head_hidden: int = 0

    # Step check tokens (0 disables). Read-only query tokens after the clean action chunk score whether the chunk
    # carries out the prompt's instruction (InfoNCE against perturbed chunks, the chunk of another step of the same
    # demo, and the same chunk under a counterfactual instruction), and predict the step's progress at the current
    # frame and whether the step ends within the chunk. Samples carry step labels only when their prompt is a step
    # caption (ck_valid); the action-perturbation negatives are used for every sample.
    ck_queries: int = 0
    ck_nce_w: float = 0.1
    ck_progress_w: float = 0.1
    ck_done_w: float = 0.1
    ck_negatives: tuple[str, ...] = ("freeze", "stretch", "gripper_hold")
    # Second prefix pass with the counterfactual instruction (instruction negative).
    ck_counterfactual_prompt: bool = True
    # Rank of a LoRA on the action expert (attention + MLP) that acts only on the check query tokens (0: none). The
    # policy's tokens never pass through it, so actions stay those of the frozen policy.
    ck_lora_rank: int = 0
    # Data (StepCheckDataset): probability that an annotated frame's prompt is replaced by its step caption, and
    # the horizon (actions) within which a step counts as ending ("done" label; the executed part of the chunk).
    ck_step_prompt_prob: float = 0.5
    ck_done_within: int = 25

    # Policy-level counterfactual contrast (0 disables): the true chunk's flow-matching error under a
    # counterfactual prompt must exceed (1 + ck_pc_ratio) times its stop-gradient true-prompt error.
    ck_pc_w: float = 0.0
    ck_pc_ratio: float = 1.0
    # False 时 hinge 对 e_true 也回传梯度，防止 e_true 被带高形成正反馈。
    ck_pc_sg_true: bool = True
    # Zero preserves the full action space; 14 excludes RoboTwin's padded coordinates from PCC only.
    ck_pc_action_dims: int = 0
    # Data (StepCheckDataset): only apply PCC if this many frames remain in the current step; 0 disables.
    ck_pc_min_remaining: int = 0
    ck_pc_kinds: tuple[str, ...] = ("arm", "object", "motion", "sibling")
    # Empty preserves sampling from every old StepCheckDataset caption pool.
    ck_cf_kinds: tuple[str, ...] = ()
    # Use the caption of the same-start sibling whose actions become ck_other_actions.
    ck_sibling_negative: bool = False
    ck_sibling_min_diff: float = 0.01

    def __post_init__(self):
        if self.ck_pc_w and not self.ck_queries:
            raise ValueError("ck_pc_w needs ck_queries")
        if not 0 <= self.ck_pc_action_dims <= self.action_dim:
            raise ValueError("ck_pc_action_dims must be between 0 and action_dim")
        if self.ck_pc_min_remaining < 0:
            raise ValueError("ck_pc_min_remaining must be nonnegative")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                **(
                    {
                        "fs_target": jax.ShapeDtypeStruct(
                            [batch_size, len(self.fs_offsets), self.fs_cameras, self.fs_dim], jnp.float32
                        ),
                        "fs_valid": jax.ShapeDtypeStruct([batch_size, len(self.fs_offsets)], jnp.float32),
                    }
                    if self.fs_offsets
                    else {}
                ),
                **(
                    {
                        "ck_cf_tokenized_prompt": jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                        "ck_cf_tokenized_prompt_mask": jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                        "ck_other_actions": jax.ShapeDtypeStruct(
                            [batch_size, self.action_horizon, self.action_dim], jnp.float32
                        ),
                        "ck_labels": jax.ShapeDtypeStruct([batch_size, 6], jnp.float32),
                    }
                    if self.ck_queries
                    else {}
                ),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
