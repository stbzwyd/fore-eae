"""NEW thin E0 worker. All legacy rollout logic is retained; only rep1 noise changes."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from step_noise_replicates_20261028 import noise, REPLICATE_NAMESPACE


def main():
    spec_path = Path(sys.argv[sys.argv.index('--spec') + 1])
    spec = json.loads(spec_path.read_text())
    rep = spec.get('replicate', 0)
    if rep not in (0, 1):
        raise ValueError('Only registered noise replicates 0/1')
    import step_eval as legacy
    legacy.step_noise = lambda seed, episode, step, call: noise(seed, episode, step, call, rep)
    def candidates(seed, episode, step, call, count):
        if type(count) is not int or count < 1:
            raise ValueError('candidates must be positive')
        return np.stack([noise(seed, episode, step, call, rep, r) for r in range(count)])
    legacy.candidate_noise = candidates
    shard = int(sys.argv[sys.argv.index('--shard') + 1])
    proof = dict(replicate=rep, namespace=None if rep == 0 else REPLICATE_NAMESPACE,
                 entropy='[43,scene_seed,episode,step,call]' + ('' if rep == 0 else '+[20261028,1]'),
                 worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 noise_source_sha256=hashlib.sha256(Path(__file__).with_name('step_noise_replicates_20261028.py').read_bytes()).hexdigest(),
                 methods_share_noise=True, legacy_rollout_unchanged=True)
    output = Path(spec['out']) / ('NOISE_REPLICATE_shard' + str(shard) + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if json.loads(output.read_text()) != proof:
            raise ValueError('Existing noise proof differs')
    else:
        with output.open('x') as f:
            json.dump(proof, f, indent=2)
    legacy.main()

if __name__ == '__main__':
    main()
