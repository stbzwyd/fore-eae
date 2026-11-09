"""CPU-only placement/dispatch tests; mock GPU snapshots and process launches."""
from pathlib import Path
import fcntl, hashlib, json, os, tempfile
import a100_curveall as q
import placement


def main():
    real_h=q.H;real_registry=q.w.read(real_h/'REGISTRY.json');checks={}
    fixture=Path(tempfile.mkdtemp(prefix='a100_dispatch_',dir=real_h/'data_manifests'))
    q.H=fixture/'training/coverage_20261109';q.E=fixture;q.R=q.H/'runtime/a100_curveall'
    q.H.mkdir(parents=True);q.R.mkdir(parents=True)
    q.core.atomic(q.H/'REGISTRY.json',real_registry)
    placement.H=q.H
    ready={'jobs':{j['name']:dict(ready=True) for j in real_registry['jobs']}}
    q.core.atomic(q.H/'READY_H20.json',ready)
    ack=placement.fence_h20(placement.plan())
    assert ack['no_training_attempts'] and placement.a100_allowed()
    after=q.w.read(q.H/'READY_H20.json')
    assert all(not after['jobs'][name]['ready'] for name in placement.JOBS)
    assert all(after['jobs'][name]['ready'] for name in after['jobs'] if name not in placement.JOBS)
    checks['h20_fence_preserves_other_jobs']='PASS'
    # Remove only fixture reservation metadata to emulate the separate A100 FS.
    for name in placement.JOBS:
        p=q.H/'runtime/jobs'/name/'ASSIGNED.json';p.rename(p.with_name('H20_RESERVED.json'))
    expected=placement.plan();expected['jobs'][placement.JOBS[0]]['cluster']='h20'
    q.core.atomic(q.H/'PLACEMENT.json',expected)
    assert q.dispatch_once()['phase']=='WAIT_ACKNOWLEDGED_A100_PLACEMENT'
    checks['mismatched_cluster_ack_blocks_a100']='PASS'
    q.core.atomic(q.H/'PLACEMENT.json',placement.plan())
    q.KEY='a100-1'
    q.core.atomic(q.E/'validation/p_continue_20261107/MANIFEST.json',dict(jobs=[dict(
        name='idle1109_blank_expanded_plain_empty',assigned_host='a100-1',summary=str(fixture/'missing_summary.json'))]))
    assert q.priority_pending()==['idle1109_blank_expanded_plain_empty']
    checks['summary_only_priority_descriptor_supported']='PASS'
    original_priority=q.priority_pending;q.priority_pending=lambda:['expandedplain_core_pending']
    assert q.dispatch_once()['phase']=='WAIT_PRIORITY_EVALUATIONS'
    checks['priority_evaluation_blocks_training']='PASS';q.priority_pending=lambda:[]
    q.snapshot=lambda:dict(idle=list(range(7)),cards={},compute_apps='someone GPU7')
    assert q.dispatch_once()['phase']=='WAIT_SINGLE_HOST_EIGHT_IDLE_GPUS'
    checks['seven_free_cards_do_not_allocate']='PASS'
    roots=[fixture/'leases1',fixture/'leases2'];q.lock_roots=lambda:roots
    states=iter([dict(idle=list(range(8))),dict(idle=list(range(7)))])
    q.snapshot=lambda:next(states)
    assert q.acquire_all() is None
    for root in roots:
        for gpu in range(8):
            with (root/f'gpu{gpu}.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checks['post_lock_gpu_race_releases_every_lease']='PASS'
    q.snapshot=lambda:dict(idle=list(range(8)),cards={},compute_apps='')
    launches=[];original_popen=q.subprocess.Popen
    class FakeProcess:
        pid=os.getpid()
    def fake_launch(command,**kwargs):
        launches.append(dict(command=command,fds=kwargs['pass_fds']));return FakeProcess()
    q.subprocess.Popen=fake_launch
    result=q.dispatch_once();assert result['phase']=='CHAINS_STARTED' and len(launches)==2
    assert set(result['assignment']['jobs'].values().__iter__().__next__())==set(range(4))
    assert sorted(sum(result['assignment']['jobs'].values(),[]))==list(range(8))
    assert all(len(v['fds'])==9 for v in launches)
    assert q.dispatch_once()['phase']=='ALREADY_ASSIGNED' and len(launches)==2
    checks['one_global_assignment_two_four_gpu_chains']='PASS'
    q.subprocess.Popen=original_popen
    # Existing evaluation descriptors accept a local final checkpoint receipt.
    job=q.jobs()[0];d=q.H/'runtime/jobs'/job['name'];cp=q.E/'checkpoints/pi05_aloha_full_base'/job['name']/'9000'
    target=q.E/'transfers/coverage_return_20261109/jobs'/job['name']/'VERIFIED.json'
    q.local_checkpoint_event(job);assert not target.exists()
    q.core.atomic(d/'jobs/main/TERMINAL.json',dict(status='COMPLETE'))
    (cp/'params').mkdir(parents=True);(cp/'assets').mkdir();(cp/'params/_METADATA').write_text('{}')
    (cp/'params/array').write_bytes(b'fixture');(cp/'_CHECKPOINT_METADATA').write_text('{}');(cp/'assets/norm.json').write_text('{}')
    q.w.event=lambda *a,**kw:None
    q.local_checkpoint_event(job);receipt=q.w.read(target)
    assert receipt['status']=='PARAMS_ASSETS_PROMOTED' and receipt['promotion']=='LOCAL_TRAINING_NO_TRANSFER'
    assert receipt['inventory']['params/array']['sha256']==hashlib.sha256(b'fixture').hexdigest()
    checks['local_final_checkpoint_unlocks_existing_eval_interface']='PASS'
    # A transfer finishing must not move an already allocated A100 batch.
    q.core.atomic(q.H/'DATA_TRANSFER_READY.json',dict(status='READY',all_chunks_and_files_sha256_verified=True))
    placement.socket.gethostname=lambda:'deepx-a100-40g-3'
    placement.remote_json=lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('Unexpected remote call'))
    assert placement.central_fallback()['status']=='A100_ALREADY_ALLOCATED'
    checks['h20_ready_cannot_override_a100_assignment']='PASS'
    (q.R/'BATCH_ASSIGNED.json').rename(q.R/'BATCH_ASSIGNED.test_archive.json')
    calls=[]
    def remote(host,argv,timeout=60):
        calls.append((host,argv))
        if '--probe-idle' in argv:return dict(idle_eight=True,hostname='fixture_h20')
        assert not placement.a100_allowed(), 'A100 must be fenced before releasing H20'
        assert q.dispatch_once()['phase']=='WAIT_ACKNOWLEDGED_A100_PLACEMENT'
        raise TimeoutError('Injected interrupted handshake')
    placement.remote_json=remote
    try:placement.central_fallback();raise AssertionError('Expected injected failure')
    except TimeoutError:pass
    assert q.w.read(q.H/'PLACEMENT_PREPARE_H20.json') and not placement.a100_allowed()
    checks['interrupted_h20_handshake_keeps_a100_fenced']='PASS'
    desired=q.w.read(q.H/'PLACEMENT_PREPARE_H20.json')['desired']
    def retry_remote(host,argv,timeout=60):
        assert '--release-h20' in argv and host==desired['target_host_key']
        assert not placement.a100_allowed()
        digest=hashlib.sha256((json.dumps(desired,indent=2)+'\n').encode()).hexdigest()
        return dict(status='H20_EXCLUSIVE_RELEASED',placement_sha256=digest)
    placement.remote_json=retry_remote
    assert placement.central_fallback()['status']=='H20_EXCLUSIVE_RELEASED'
    assert q.dispatch_once()['phase']=='EXCLUSIVE_H20_ASSIGNMENT'
    checks['h20_handshake_resume_commits_one_exclusive_cluster']='PASS'
    result=dict(status='PASS',checks=checks,fixture=str(fixture),gpu_or_trainer_started=False,
        actual_a100_data_manifest=str(real_h/'data_manifests/curveall.json'),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [real_h/'a100_curveall.py',real_h/'placement.py']})
    q.core.atomic(real_h/'CPU_A100_DISPATCH.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
