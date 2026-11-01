"""One-step policy endpoint auxiliary; no extra head and no ODE backward pass.

The prediction is the original Pi0 action head. Visual augmentation is executed
once on A, then reused for B; B may differ only in its tokenized instruction.
The frozen production Pi0 source is neither modified nor subclassed.
"""
import dataclasses
import jax
import jax.numpy as jnp


def predict_velocity(model, observation, noisy_actions, time):
    # Same joint prefix/suffix action forward as Pi0.compute_loss_and_metrics.
    # Kept separate from check/foresight auxiliaries on purpose.
    from openpi.models.pi0 import make_attn_mask
    prefix_tokens,prefix_mask,prefix_ar_mask=model.embed_prefix(observation)
    suffix_tokens,suffix_mask,suffix_ar_mask,adarms_cond=model.embed_suffix(observation,noisy_actions,time)
    input_mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
    ar_mask=jnp.concatenate([prefix_ar_mask,suffix_ar_mask],axis=0)
    (prefix_out,suffix_out),_=model.PaliGemma.llm(
        [prefix_tokens,suffix_tokens],mask=make_attn_mask(input_mask,ar_mask),
        positions=jnp.cumsum(input_mask,axis=1)-1,adarms_cond=[None,adarms_cond])
    return model.action_out_proj(suffix_out[:,-model.action_horizon:])


def coupled_observations(observation_a,observation_b,rng,*,train):
    from openpi.models import model as base
    prepared=base.preprocess_observation(rng,observation_a,train=train)
    other=dataclasses.replace(prepared,tokenized_prompt=observation_b.tokenized_prompt,
                               tokenized_prompt_mask=observation_b.tokenized_prompt_mask,
                               token_ar_mask=observation_b.token_ar_mask,
                               token_loss_mask=observation_b.token_loss_mask)
    return prepared,other


def assert_shared_inputs(observation_a,observation_b):
    """CPU input contract, called before sharding/JIT, never compares tracers."""
    import numpy as np
    if set(observation_a.images)!=set(observation_b.images) or set(observation_a.image_masks)!=set(observation_b.image_masks):
        raise ValueError('Paired image keys differ')
    if not np.array_equal(np.asarray(observation_a.state),np.asarray(observation_b.state)):
        raise ValueError('Paired states differ')
    for key in observation_a.images:
        if not np.array_equal(np.asarray(observation_a.images[key]),np.asarray(observation_b.images[key])):
            raise ValueError('Paired camera observations differ: '+key)
    for key in observation_a.image_masks:
        if not np.array_equal(np.asarray(observation_a.image_masks[key]),np.asarray(observation_b.image_masks[key])):
            raise ValueError('Paired camera masks differ: '+key)
    for obs in (observation_a,observation_b):
        if obs.tokenized_prompt is None or obs.tokenized_prompt_mask is None:raise ValueError('Paired caption tokens missing')
        if any(getattr(obs,k,None) is not None for k in ('fs_target','fs_valid','ck_labels','ck_other_actions','ck_cf_tokenized_prompt','ck_cf_tokenized_prompt_mask')):
            raise ValueError('Auxiliary paired observations must not carry legacy check/foresight targets')
