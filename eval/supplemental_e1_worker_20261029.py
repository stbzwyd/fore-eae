"""Unchanged E1 rollout, with explicit per-shard sampling-noise provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import eae_run as native

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--shard',type=int,required=True)
    args,_=parser.parse_known_args();spec=json.loads(args.spec.read_text())
    expected=int(spec.get('replicate',0));assert expected in (0,1)
    audit_path=args.spec.parent/f'NOISE_AUDIT_shard{args.shard}.json'
    previous=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    if previous and previous.get('replicate')!=expected:raise ValueError('Existing noise audit replicate differs')
    original=native.noise;seen=previous.get('first_calls',{});calls=previous.get('calls',0)
    def audited(scene_seed,episode,call,replicate=0):
        nonlocal calls
        if replicate!=expected:raise ValueError('Actual E1 replicate differs from spec')
        result=original(scene_seed,episode,call,replicate)
        old=original(scene_seed,episode,call,0)
        if replicate==1 and np.array_equal(result,old):raise ValueError('Rep1 sampling noise repeated rep0')
        if replicate==0:np.testing.assert_array_equal(result,old)
        if call==0:
            seen[str(scene_seed)+'/'+str(episode)]=dict(scene_seed=scene_seed,episode=episode,
                actual_sha256=hashlib.sha256(result.tobytes()).hexdigest(),rep0_sha256=hashlib.sha256(old.tobytes()).hexdigest())
            save('RUNNING')
        calls+=1
        return result
    def save(status):
        native.atomic(args.spec.parent/f'NOISE_AUDIT_shard{args.shard}.json',dict(status=status,
            replicate=expected,noise_entropy='[42,scene_seed,episode,call] + ([replicate] if replicate else [])',
            native_rollout=str(Path(native.__file__).resolve()),native_rollout_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
            execute=spec['execute'],horizon=50,dimensions=32,calls=calls,first_calls=seen,updated_epoch=time.time()))
    native.noise=audited;save('STARTED')
    try:native.main()
    except BaseException:save('FAILED');raise
    else:save('COMPLETE')

if __name__=='__main__':main()
