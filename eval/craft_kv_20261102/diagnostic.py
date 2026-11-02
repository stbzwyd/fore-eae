"""Same-checkpoint CRAFT cache interventions; no training or checkpoint loading.

All arrays stay in their original NumPy/JAX backend until reporting. K/V leaves
must have the CRAFT layout [layer, batch, query, ...]. Cache statistics describe
numerical changes, not semantic correctness. The 2x2 is a wiring control: with
identical state input, state_A == state_B, so B-skill/A-state is natural B.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np


def _map(fn, *trees):
    first = trees[0]
    if isinstance(first, dict):
        if any(set(t) != set(first) for t in trees):
            raise ValueError("Cache tree keys differ")
        return {k: _map(fn, *(t[k] for t in trees)) for k in first}
    if isinstance(first, (tuple, list)):
        if any(type(t) is not type(first) or len(t) != len(first) for t in trees):
            raise ValueError("Cache tree structures differ")
        return type(first)(_map(fn, *(t[i] for t in trees)) for i in range(len(first)))
    return fn(*trees)


def _leaves(tree):
    out = []
    _map(lambda value: out.append(value), tree)
    return out


def _equal(a, b):
    if a is None or b is None:
        return a is b
    try:
        checks = []
        _map(lambda x, y: checks.append(np.array_equal(x, y)), a, b)
        return all(checks)
    except (ValueError, TypeError):
        return False


def cache_max_abs(a, b):
    differences = []
    def diff(x, y):
        if x.shape != y.shape:
            raise ValueError("Cache leaf shapes differ")
        if not np.isfinite(np.asarray(x)).all() or not np.isfinite(np.asarray(y)).all():
            raise ValueError("Nonfinite cache")
        differences.append(float(np.max(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)))))
    _map(diff, a, b)
    if not differences:
        raise ValueError("Empty cache")
    return max(differences)


@dataclass(frozen=True)
class PreparedPair:
    owner_id: int
    checkpoint_identity: str
    observation_a: Any
    observation_b: Any
    skill_a: Any
    skill_b: Any
    state_a: Any
    state_b: Any
    next_position: Any
    layers: int


@dataclass(frozen=True)
class ExpertPair:
    """Caller must independently verify provenance; this class cannot do so.

    Actions must share the policy's normalized/delta coordinate convention.
    time_mask is the common valid support, excluding cross-step/padded frames.
    """
    actions_a: Any
    actions_b: Any
    time_mask: Any
    same_start_state_verified: bool
    same_coordinate_convention_verified: bool
    provenance: str


def prepare_pair(model, observation_a, observation_b, *, checkpoint_identity):
    """Encode two equal-length commands on exactly the same observed state.

    Unequal mask/length is rejected rather than silently mixing different RoPE
    positions. The caller can supply genuine equal-token-length paraphrases and
    record them; adding artificial padding does not solve position confounding.
    """
    if not checkpoint_identity:
        raise ValueError("A checkpoint path/hash is required")
    for name in ("images", "image_masks", "state", "craft_state_tokenized_prompt",
                 "craft_state_tokenized_prompt_mask"):
        if not _equal(getattr(observation_a, name), getattr(observation_b, name)):
            raise ValueError("Observed state must be fixed: " + name)
    if not _equal(observation_a.tokenized_prompt_mask, observation_b.tokenized_prompt_mask):
        raise ValueError("Prompt mask/length differs: RoPE-confounded pair rejected")
    a, sa, qa, pa = model._prepare(observation_a, train=False)
    b, sb, qb, pb = model._prepare(observation_b, train=False)
    if not _equal(pa, pb):
        raise ValueError("Query/action positions differ: RoPE-confounded pair rejected")
    all_leaves = [*_leaves(sa), *_leaves(sb), *_leaves(qa), *_leaves(qb)]
    if not all_leaves or any(x.ndim < 3 for x in all_leaves):
        raise ValueError("Expected nonempty [layer,batch,query,...] caches")
    layers = all_leaves[0].shape[0]
    if any(x.shape[0] != layers for x in all_leaves):
        raise ValueError("Cache layer counts differ")
    cache_max_abs(sa, sb)
    cache_max_abs(qa, qb)
    return PreparedPair(id(model), checkpoint_identity, a, b, sa, sb, qa, qb, pa, layers)


def _owner(model, pair):
    if id(model) != pair.owner_id:
        raise ValueError("Cross-model/checkpoint cache exchange is not supported")


def _namespace(pair):
    # Pi0's typed timestep accepts JAX arrays, not NumPy arrays. Keep the cache
    # backend instead of weakening upstream runtime type checks.
    if hasattr(_leaves(pair.skill_a)[0], "at"):
        import jax.numpy as jnp
        return jnp
    return np


def replace_layers(recipient, donor, layers):
    indices = tuple(int(i) for i in layers)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Layer group must be nonempty and contain no duplicates")
    def swap(a, b):
        if a.shape != b.shape or min(indices) < 0 or max(indices) >= a.shape[0]:
            raise ValueError("Invalid cache shape or layer index")
        if hasattr(a, "at"):
            import jax.numpy as jnp
            idx = jnp.asarray(indices)
            return a.at[idx].set(b[idx])
        result = np.array(a, copy=True)
        result[list(indices)] = np.asarray(b)[list(indices)]
        return result
    return _map(swap, recipient, donor)


def _executed(array, mask):
    value = np.asarray(array, dtype=np.float64)
    if value.ndim != 3 or value.shape[-1] < 14:
        raise ValueError("Expected actions [batch,horizon,>=14]")
    if mask is None:
        support = np.ones(value.shape[:2], dtype=bool)
    else:
        raw_mask = np.asarray(mask)
        if not np.isin(raw_mask, [0, 1]).all():
            raise ValueError("Time mask must be Boolean/0-1")
        support = raw_mask.astype(bool)
        if support.shape != value.shape[:2]:
            raise ValueError("Time-mask shape mismatch")
    selected = value[..., :14][support]
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite executed action on valid support")
    return selected.reshape(-1), int(support.sum())


def action_response(a, b, *, time_mask=None):
    """Only real 14D coordinates and explicitly retained frames are measured."""
    av, count = _executed(a, time_mask)
    bv, _ = _executed(b, time_mask)
    if av.shape != bv.shape:
        raise ValueError("Action shapes differ")
    if not count:
        return dict(valid_frames=0, delta_rms=None, delta_l2=None, relative_delta_l2=None)
    delta = np.linalg.norm(bv-av)
    baseline = np.linalg.norm(av)
    return dict(valid_frames=count, delta_rms=float(np.sqrt(np.mean((bv-av)**2))),
                delta_l2=float(delta), relative_delta_l2=float(delta/baseline) if baseline > 1e-12 else None)


def expert_alignment(actions_a, actions_b, expert):
    if not expert.same_start_state_verified or not expert.same_coordinate_convention_verified or not expert.provenance:
        raise ValueError("Expert alignment requires verified same-start/coordinate provenance")
    if np.shape(actions_a)[:2] != np.shape(expert.actions_a)[:2] or np.shape(actions_b)[:2] != np.shape(expert.actions_b)[:2]:
        raise ValueError("Predicted/expert batch/horizon shapes differ")
    pa, count = _executed(actions_a, expert.time_mask)
    pb, _ = _executed(actions_b, expert.time_mask)
    ea, _ = _executed(expert.actions_a, expert.time_mask)
    eb, _ = _executed(expert.actions_b, expert.time_mask)
    dp, de = pb-pa, eb-ea
    pn, en = np.linalg.norm(dp), np.linalg.norm(de)
    cosine = float(np.dot(dp,de)/(pn*en)) if pn > 1e-12 and en > 1e-12 else None
    return dict(cosine=cosine, prediction_delta_l2=float(pn), expert_delta_l2=float(en),
                valid_frames=count, provenance=expert.provenance,
                interpretation="Same-noise sampled action difference; not rollout success")


def velocity_cases(model, pair, noisy_actions, flow_time, *, layer_groups=None):
    """Raw velocity interventions at the SAME x_t/t; no expert cosine here.

    Flow convention is x_t=t*noise+(1-t)*a and integration runs t=1 -> 0.
    An x0 estimate is x_t - t*v, so velocity response has the opposite sign to
    an infinitesimal denoising action response. Prefer sample_cases for alignment.
    """
    _owner(model, pair)
    if np.shape(flow_time) != (np.shape(noisy_actions)[0],):
        raise ValueError("flow_time must have one value per batch member")
    xp = _namespace(pair)
    noisy_actions, flow_time = xp.asarray(noisy_actions), xp.asarray(flow_time, dtype=xp.float32)
    def evaluate(skill, state):
        return model._velocity(pair.observation_a, skill, state, noisy_actions, flow_time, pair.next_position)
    return _cases(pair, evaluate, layer_groups)


def _cases(pair, evaluate, layer_groups):
    out = {"AA": evaluate(pair.skill_a,pair.state_a), "BA": evaluate(pair.skill_b,pair.state_a),
           "AB": evaluate(pair.skill_a,pair.state_b), "BB": evaluate(pair.skill_b,pair.state_b)}
    groups = [(i,) for i in range(pair.layers)] if layer_groups is None else layer_groups
    for group in groups:
        name = ",".join(map(str, group))
        out["patch_A_with_B:"+name] = evaluate(replace_layers(pair.skill_a,pair.skill_b,group),pair.state_a)
        out["revert_B_to_A:"+name] = evaluate(replace_layers(pair.skill_b,pair.skill_a,group),pair.state_b)
    return out


def sample_cases(model, pair, noise, *, num_steps=10, layer_groups=None):
    """Full Euler action sampling from a COMMON pure-noise array.

    Each intervention keeps the same chosen cache throughout denoising. Python
    iteration is deliberate for a small diagnostic API, not a throughput claim.
    Models/caches/arrays may be JAX; the caller owns resource locks and loading.
    """
    _owner(model, pair)
    if not isinstance(num_steps,int) or num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if np.ndim(noise) != 3:
        raise ValueError("Expected noise [batch,horizon,action_dim]")
    xp = _namespace(pair)
    noise = xp.asarray(noise)
    def evaluate(skill,state):
        x, time = noise, 1.0
        for _ in range(num_steps):
            t = xp.full((x.shape[0],),time,dtype=xp.float32)
            v = model._velocity(pair.observation_a,skill,state,x,t,pair.next_position)
            x = x - (1.0/num_steps)*v
            time -= 1.0/num_steps
        return x
    return _cases(pair,evaluate,layer_groups)


def summarize(pair, cases, *, time_mask=None, expert_pair=None, sampled_actions=False):
    if expert_pair is not None and not sampled_actions:
        raise ValueError("Expert alignment is only defined here for full sampled actions")
    report = dict(checkpoint_identity=pair.checkpoint_identity,
                  diagnostic_only=True, sampled_actions=sampled_actions,
                  skill_cache_max_abs=cache_max_abs(pair.skill_a,pair.skill_b),
                  state_cache_max_abs=cache_max_abs(pair.state_a,pair.state_b),
                  wiring_controls={"AA_vs_AB":action_response(cases['AA'],cases['AB'],time_mask=time_mask),
                                   "BA_vs_BB":action_response(cases['BA'],cases['BB'],time_mask=time_mask)},
                  responses={name:action_response(cases['AA'],value,time_mask=time_mask) for name,value in cases.items()},
                  caveat="2x2 is wiring/isolation only; cache differences are not semantic correctness. Layer patches may be off-distribution.")
    if expert_pair is not None:
        report['expert_alignment']={name:expert_alignment(cases['AA'],value,expert_pair)
                                    for name,value in cases.items() if name != 'AA'}
    return report
