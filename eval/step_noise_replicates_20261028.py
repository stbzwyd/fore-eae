"""E0 noise contract: rep0 is legacy byte-identical; rep1 is a separate stream."""
import numpy as np

REPLICATE_NAMESPACE = 20261028

def noise(seed, episode, step, call, replicate=0, candidate=0):
    if type(replicate) is not int or replicate not in (0, 1):
        raise ValueError('Only the authorized E0 replicate 0/1 is supported')
    entropy = [43, int(seed), int(episode), int(step), int(call)]
    if replicate:
        entropy += [REPLICATE_NAMESPACE, replicate]
    if candidate:
        entropy += [int(candidate)]
    return np.random.default_rng(np.random.SeedSequence(entropy)).standard_normal((50, 32)).astype(np.float32)
