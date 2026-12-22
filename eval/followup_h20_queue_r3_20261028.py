"""CPU scheduling only: finish both s43 E0 noise reps and E1 before press."""
from pathlib import Path
import followup_h20_queue_r2_20261027 as r
entry=r.entry;pool=r.pool;FILE=Path(__file__).resolve();entry.FILE=FILE;entry.base.__file__=str(FILE)
original_pending=entry.FinitePool.pending
MODELS=('motiona100_20261027_v2_push_s43','explore_e1_bridge_s43')

def s43_waiting():
    waiting=[]
    for exp in MODELS:
        cp=str(entry.ROOT/'checkpoints/pi05_aloha_full_base'/exp/'5000')
        for kind,rep,name,folder in [('e0',0,'e0_followup20261027_'+exp,'followup_eval_20261027'),
                ('e1',0,'e1_followup20261027_'+exp,'followup_eval_20261027'),
                ('e0',1,'e0_noise20261028_'+exp+'_rep1','e0_noise_replicates_20261028')]:
            try:pool.old.eval_complete(name,kind,cp,rep,'check');continue
            except (pool.old.Pending,pool.old.Review,OSError,ValueError,KeyError):pass
            state=pool.read(entry.ROOT/'validation'/folder/'state'/(pool.slug(name)+'.json'),{})
            if state.get('status') in pool.FINISHED:continue
            waiting.append(name)
    return waiting

def pending(self):
    jobs=original_pending(self);waiting=s43_waiting();output=[]
    for job in jobs:
        if job['exp']=='motiona100_20261027_v2_push_press_s42' and waiting:
            self.errors[job['name']]='WAIT_HIGHER_PRIORITY_S43_E0_REP0_REP1_E1: '+','.join(waiting)
        else:output.append(job)
    return output
entry.FinitePool.pending=pending
if __name__=='__main__':raise SystemExit(entry.main())
