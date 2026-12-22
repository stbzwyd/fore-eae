"""CPU scheduling only: press is below the already authorized s43 noise repetitions."""
from pathlib import Path
import e0_noise_queue_r3_20261028 as r
q=r.q;FILE=Path(__file__).resolve();q.FILE=FILE;q.base.__file__=str(FILE)

def higher_ready_jobs():
    output=[]
    for relative in ('validation/exploration_eval_20261027','validation/followup_eval_20261027'):
        folder=q.ROOT/relative
        for job in q.pool.read(folder/'manifest.json',{}).get('jobs',[]):
            if job.get('kind') not in ('e0','e1') or job.get('exp')=='motiona100_20261027_v2_push_press_s42':continue
            try:q.base._result_check(job);continue
            except(q.pool.old.Pending,q.pool.old.Review,OSError,ValueError,KeyError):pass
            state=q.pool.read(folder/'state'/(q.pool.slug(job['name'])+'.json'),{})
            if state.get('status') in q.pool.FINISHED:continue
            exp=job.get('exp')
            if exp and any((q.ROOT/'validation'/kind/'checkpoints'/(exp+'.json')).exists() for kind in ('exploration_handoff_20261027','followup_handoff_20261027')):output.append(job['name'])
    return output
q.higher_ready_jobs=higher_ready_jobs
if __name__=='__main__':
    import sys
    if '--supervise' in sys.argv:raise SystemExit(q.supervise())
    raise SystemExit(q.base.main())
