"""Same action-noise family as EAE repetitions, with fixed repeat1."""
import numpy as np
def noise(scene_seed,episode,call):
 return np.random.default_rng(np.random.SeedSequence([42,scene_seed,episode,call,1])).standard_normal((50,32)).astype(np.float32)
