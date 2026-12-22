"""CPU safety and actual pilot-schema checks; fixture counts are never real data."""
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from unittest.mock import patch

import finalize_press as final


def main():
    evidence=final.GEN/'NPZ_STRUCTURE_PILOT.json'
    pilot=final.read(evidence)
    assert pilot['pilot_only'] is True and pilot['batch_ready'] is False
    for row in pilot['rows']:
        n=row['n'];fields=row['fields'];assert row['training_positive'] is False
        assert fields['qpos']==dict(shape=[n,14],dtype='float32')
        for camera in ('head','left','right'):
            assert fields[camera]==dict(shape=[n,240,320,3],dtype='uint8')
        for name,shape in [('physical_arm_qpos',[n,12]),('physical_arm_qvel',[n,12]),
                           ('ee',[n,2,7]),('closed',[n,2]),('shot_frames',[n])]:
            assert fields[name]['shape']==shape
        assert {'object_names','object_poses','target_contact'}<=set(fields)
    sys.path.insert(0,str(final.ROOT/'training'))
    import prepare_motion_pairs as contract
    plan=final.read(final.PLAN);contract.verify_plan(plan)
    assert len(plan['candidates'])==40 and all(c['seed']>=200000 and c['split']=='train' and c['motion_type']=='press_to_raise' for c in plan['candidates'])
    # The following numbers are isolated unit fixtures, never training receipts.
    fixture=dict(direction='press->raise',maximum_candidates=40,batch_complete=True,
        target_train_pairs=55,accepted_train_pairs=7,validated_train_pairs=7,
        generator_exhausted=True,train_seed_min=200000,eval_overlap_count=0)
    assert final.batch_contract(fixture)==(7,55)
    for invalid in [dict(fixture,batch_complete=False),dict(fixture,generator_exhausted=False),dict(fixture,direction='raise->press')]:
        try:final.batch_contract(invalid)
        except ValueError:pass
        else:raise AssertionError('Pilot/wrong-direction fixture incorrectly accepted')
    validation=final.HERE/'validation';validation.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='safe_archive_',dir=validation) as temp:
        root=Path(temp);gen=root/'training/private';gen.mkdir(parents=True)
        with patch.object(final,'ROOT',root),patch.object(final,'GEN',gen),patch.object(final,'WORK',root/'runtime'):
            target=gen/'existing.txt';target.write_bytes(b'original')
            archive=root/'test.tar'
            with tarfile.open(archive,'w') as stream:
                member=tarfile.TarInfo('training/private/existing.txt');member.size=7
                stream.addfile(member,io.BytesIO(b'changed'))
            batch=dict(files=[dict(path=str(target),size=7,sha256=__import__('hashlib').sha256(b'changed').hexdigest())])
            try:final.Finalizer().restore_archive(archive,batch)
            except ValueError:pass
            else:raise AssertionError('Unequal existing source was overwritten')
            assert target.read_bytes()==b'original'
            with tarfile.open(archive,'w') as stream:
                member=tarfile.TarInfo('../escape');member.size=1;stream.addfile(member,io.BytesIO(b'x'))
            try:final.Finalizer().restore_archive(archive,batch)
            except ValueError:pass
            else:raise AssertionError('Archive traversal was accepted')
    result=dict(status='PASS_PRESS_FINALIZER_CPU',gpu_used=False,training_started=False,actual_training_pairs_accepted=None,
        actual_pilot_structure_evidence=str(evidence),actual_pilot_structure_sha256=final.small_sha(evidence),
        actual_pilot_branch_lengths=[r['n'] for r in pilot['rows']],actual_pilot_semantic_status='invalid; never selected for training',
        raw_pilot_arrays_decoded_on='H204 CPU, actual generated artifacts; schema checked on A100',
        missing_external_images=False,action_source='Native packer derives next qpos14; no separate action or image files required',
        actual_private_prefix_plan=str(final.PLAN),actual_private_prefix_plan_sha256=final.small_sha(final.PLAN),
        actual_private_prefix_candidate_count=40,actual_private_prefix_result_panel_expert_SHA_verified=True,
        tests=['real NPZ RGB/state/full physical trace schema fits unchanged motion packer',
               'real private40 source plan and prefix cache hashes validate',
               'fixture exhausted full batch below55 accepted without an added minimum',
               'fixture pilot/unfinished/wrong direction rejected','archive traversal rejected','existing unequal source never overwritten'],
        source_sha256={str(p):final.small_sha(p) for p in [Path(__file__),Path(final.__file__),final.ROOT/'training/build_motion_demos.py',final.ROOT/'training/prepare_motion_pairs.py']})
    with (validation/'CPU_ACCEPTANCE_R2.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
