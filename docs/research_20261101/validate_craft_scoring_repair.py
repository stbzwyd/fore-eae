"""CPU-only counterexamples and contract checks, no production integration."""
import json
import os
from pathlib import Path
import sys

os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training/loss_variants'))

import jax
import jax.numpy as jnp
import numpy as np
from craft_scoring_repair_20261101 import (
    executed_skill_score, masked_executed_mse,
)


def main():
    target = jnp.zeros((1, 50, 32))
    actions = jnp.zeros_like(target)
    full = jnp.ones((1, 50))
    within = (jnp.arange(50)[None] < 7).astype(jnp.float32)
    padded = target.at[..., 14:].set(1)
    future = target.at[:, 7:, :14].set(1)

    def old_score(v):
        return -jnp.mean(jnp.square(v-target), axis=(-1, -2)) / (
            1+jnp.mean(jnp.square(actions), axis=(-1, -2)))
    def ce(pos, neg):
        return -jax.nn.log_softmax(jnp.stack([pos, neg, neg, neg])/.1, axis=0)[0]
    old_padding_ce = float(ce(old_score(target), old_score(padded))[0])
    new_padding_ce = float(ce(executed_skill_score(target,target,actions,full),
                               executed_skill_score(padded,target,actions,full))[0])
    assert old_padding_ce < .02
    np.testing.assert_allclose(new_padding_ce, np.log(4), rtol=1e-6)

    old_future_ce = float(ce(old_score(target), old_score(future))[0])
    new_future_ce = float(ce(executed_skill_score(target,target,actions,within),
                              executed_skill_score(future,target,actions,within))[0])
    assert old_future_ce < .1
    np.testing.assert_allclose(new_future_ce, np.log(4), rtol=1e-6)

    pred=jnp.ones_like(target)
    loss=lambda v: jnp.sum(masked_executed_mse(v,target,within))
    gradient=jax.grad(loss)(pred)
    assert bool(jnp.all(gradient[...,14:]==0))
    assert bool(jnp.all(gradient[:,7:,:]==0))
    assert bool(jnp.all(gradient[:,:7,:14]!=0))
    np.testing.assert_allclose(loss(pred),1)
    assert float(masked_executed_mse(pred,target,jnp.zeros_like(full))[0])==0

    a=jnp.ones_like(actions)*2
    score=executed_skill_score(pred,target,a,within)
    np.testing.assert_allclose(score,-.2)
    np.testing.assert_array_equal(jax.jit(executed_skill_score)(pred,target,a,within), score)
    perturbed_actions=a.at[...,14:].set(1000).at[:,7:,:].set(1000)
    np.testing.assert_array_equal(executed_skill_score(pred,target,perturbed_actions,within), score)

    result=dict(status='PASS',device=str(jax.devices()[0]),
        production_integrated=False,
        padding_counterexample=dict(old_CE=old_padding_ce,repaired_CE=new_padding_ce,
                                    changed_executed_predictions=False),
        boundary_counterexample=dict(old_CE=old_future_ce,repaired_CE=new_future_ce,
                                     changed_current_step_predictions=False),
        gradient_padding_max_abs=float(jnp.max(jnp.abs(gradient[...,14:]))),
        gradient_future_max_abs=float(jnp.max(jnp.abs(gradient[:,7:,:]))),
        real_current_step_gradient_nonzero=True,normalization_support_consistent=True,
        zero_timestep_mask_finite=True,jit_consistent=True,
        note='These are objective counterexamples and helper checks, not evidence that a trained model exploited them.')
    out=Path(__file__).with_name('CRAFT_SCORING_REPAIR_CPU.json')
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
