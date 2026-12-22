"""Rep1 continuation: complete result evidence takes priority over stale pool state."""
from pathlib import Path
import e0_noise_queue_20261028 as q
FILE=Path(__file__).resolve();q.FILE=FILE;q.base.__file__=str(FILE)
original_manifest=q.build_manifest

def manifest():
    value=original_manifest()
    value['source_plans'][str(FILE.with_name('e0_noise_queue_20261028.py'))]=q.pool.sha(FILE.with_name('e0_noise_queue_20261028.py'))
    return value

def higher_ready_jobs():
    pending=[]
    for relative in ('validation/exploration_eval_20261027','validation/followup_eval_20261027'):
        directory=q.ROOT/relative
        for job in q.pool.read(directory/'manifest.json',{}).get('jobs',[]):
            if job.get('kind') not in ('e0','e1'):continue
            try:
                q.base._result_check(job)
                continue
            except (q.pool.old.Pending,q.pool.old.Review,OSError,ValueError,KeyError):pass
            state=q.pool.read(directory/'state'/(q.pool.slug(job['name'])+'.json'),{})
            if state.get('status') in q.pool.FINISHED:continue
            exp=job.get('exp')
            if exp and any((q.ROOT/'validation'/kind/'checkpoints'/(exp+'.json')).exists() for kind in ('exploration_handoff_20261027','followup_handoff_20261027')):
                pending.append(job['name'])
    return pending
q.higher_ready_jobs=higher_ready_jobs;q.base.build_manifest=manifest
if __name__=='__main__':
    import sys
    if '--supervise' in sys.argv:raise SystemExit(q.supervise())
    raise SystemExit(q.base.main())
