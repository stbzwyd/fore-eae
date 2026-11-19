"""Keep the expanded backbone's AdamW and train its new scalar at a fixed LR."""
import dataclasses

import jax
import optax


def parameter_group(path, _):
    keys = [getattr(part, 'key', None) for part in path]
    return 'gate' if 'supp_alpha' in keys else 'backbone'


def parameter_groups(params):
    labels = jax.tree_util.tree_map_with_path(parameter_group, params)
    if jax.tree.leaves(labels).count('gate') != 1:
        raise ValueError('Expected exactly one trainable supp_alpha scalar')
    return labels


@dataclasses.dataclass(frozen=True)
class GateAdamW:
    base: object

    def create(self, lr, weight_decay_mask=None):
        adam = dict(b1=self.base.b1, b2=self.base.b2, eps=self.base.eps)
        groups = {
            'backbone': optax.adamw(lr, **adam, weight_decay=self.base.weight_decay,
                                    mask=weight_decay_mask),
            'gate': optax.adamw(5e-3, **adam, weight_decay=0.0),
        }
        return optax.chain(optax.clip_by_global_norm(self.base.clip_gradient_norm),
                           optax.multi_transform(groups, parameter_groups))
