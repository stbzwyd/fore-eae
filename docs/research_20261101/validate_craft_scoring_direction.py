"""Verify directions of the repaired scalar objectives, CPU only.

This is not a direction claim about the combined network training objective.
The original counterexample/contract receipt is preserved separately.
"""
import json
from pathlib import Path
from validate_craft_scoring_repair import jax, jnp, np
from craft_scoring_repair_20261101 import executed_skill_score, masked_executed_mse

z=jnp.zeros((1,50,32)); mask=(jnp.arange(50)[None]<7).astype(jnp.float32)
pred=jnp.ones_like(z)*.5
positive=lambda v:jnp.sum(masked_executed_mse(v,z,mask))
g=jax.grad(positive)(pred)
before=float(positive(pred));after=float(positive(pred-.1*g))
assert 0<after<before

def contrast(negative):
    ps=executed_skill_score(z,z,z,mask)
    ns=executed_skill_score(negative,z,z,mask)
    return -jax.nn.log_softmax(jnp.stack([ps,ns,ns,ns])/.1,axis=0)[0,0]
gneg=jax.grad(contrast)(pred)
nextneg=pred-.1*gneg
assert float(contrast(nextneg))<float(contrast(pred))
assert bool(jnp.all(nextneg[:,:7,:14]>pred[:,:7,:14]))
assert bool(jnp.all(nextneg[:,:,14:]==pred[:,:,14:]))
assert bool(jnp.all(nextneg[:,7:,:]==pred[:,7:,:]))

out=dict(status='PASS',production_integrated=False,
    positive_mse_before=before,positive_mse_after=after,
    contrast_CE_before=float(contrast(pred)),contrast_CE_after=float(contrast(nextneg)),
    negative_executed_current_error_increased=True,padding_unchanged=True,
    future_unchanged=True,
    note='Correct directions for isolated objective in prediction space; not a claim that combined network updates improve rollout behavior.')
with Path(__file__).with_name('CRAFT_SCORING_DIRECTION_CPU.json').open('x') as f:
    json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out))
