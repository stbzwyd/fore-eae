"""CPU fixture: priority phases, native adoption, and keeper child entry."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import controller_s43_priority_20261104 as wrapper
import s43_priority_20261104 as gate


def main():
    checks = {}
    jobs = [dict(name=n, batch_id=gate.BATCH, schedule_priority=[0, 1000, i]) for i, n in enumerate(gate.EXPECTED)]
    lower = dict(name='aux03_e1', batch_id='old', schedule_priority=[0, 0, 0])
    states = {n: {'status': 'PENDING'} for n in gate.EXPECTED}
    assert gate.decide([], {}, {}, {})['phase'] == 'WAIT_S43_REGISTRATION'
    assert gate.decide(jobs[:-1], states, {}, {})['phase'] == 'WAIT_S43_REGISTRATION'
    checks['missing_or_partial_registration_never_releases_lower_jobs'] = True
    for name in gate.E0: states[name] = {'status':'RUNNING'}
    decision = gate.decide(jobs, states, {}, {})
    assert decision['phase']=='S43_E0' and set(decision['eligible_names'])==set(gate.E0)
    assert not decision['allow_low_priority']
    for name in gate.E0: states[name] = {'status':'COMPLETE'}
    for name in gate.E1: states[name] = {'status':'RUNNING'}
    decision=gate.decide(jobs,states,{}, {})
    assert decision['phase']=='S43_E1' and not decision['allow_low_priority']
    assert set(decision['eligible_names'])==set(gate.E1)
    for name in gate.E1:states[name]={'status':'COMPLETE'}
    assert gate.decide(jobs,states,{}, {})['phase']=='RELEASED'
    states[gate.E1[0]]={'status':'FAILED'}
    decision=gate.decide(jobs,states,{}, {})
    assert decision['phase']=='RELEASED_WITH_ERRORS' and decision['allow_low_priority']
    assert decision['failed_eval_jobs']==[gate.E1[0]]
    checks['six_e0_terminal_then_three_e1_terminal_then_release'] = True
    stopped={'phase':'NEEDS_ATTENTION'}
    assert gate.decide([],{},stopped,{},False)['phase']=='BYPASS_TRAINING_FAILED'
    assert not gate.decide([],{},stopped,{},True)['allow_low_priority']
    assert not gate.decide([],{},stopped,{'status':'COMPLETE'},False)['allow_low_priority']
    checks['only_inactive_real_training_failure_bypasses_with_reason'] = True
    with tempfile.TemporaryDirectory(prefix='s43_priority_cpu_',dir=gate.HERE) as folder:
        root=Path(folder)
        gate.publish(gate.decide([],{},stopped,{},False),shared=root)
        assert gate.read(root/'validation/s43_priority_20261104/GATE.json')['phase']=='BYPASS_TRAINING_FAILED'
        assert len(list((root/'validation/s43_priority_20261104/events').glob('*.json')))==1
        checks['bypass_reason_preserved_in_transition_event'] = True
        runtime=root/'training/bottleneck_s43_20261104/runtime_h20'
        gate.atomic(runtime/'CURRENT.json',dict(phase='NEEDS_ATTENTION',owner={'pid':123}))
        with patch.object(gate,'alive',lambda owner:owner.get('pid')==123),patch.object(gate,'trainer_alive',lambda runtime:False):
            assert gate.inspect([],{},root=root,shared=root)['phase']=='BYPASS_TRAINING_FAILED'
        checks['live_failed_cpu_controller_is_not_a_live_trainer']=True
        reconciled=[]; resource_snapshot=[]
        def native_reconcile(state,all_jobs):
            reconciled.extend(j['name'] for j in all_jobs)
            state['jobs']['aux03_e1']={'status':'COMPLETE','adopted':True}
        def native_resources(state):
            resource_snapshot.append(dict(state['idle_since']))
            return [0,1,2,3,4,5,6,7]
        with patch.object(wrapper.native,'jobs_and_phase2',lambda:(jobs+[lower],{'selection_complete':True})), \
             patch.object(wrapper.native,'reconcile',native_reconcile), \
             patch.object(wrapper.native,'resources',native_resources), \
             patch.object(wrapper.native,'__file__',wrapper.native.__file__), \
             patch.object(wrapper.gate,'publish',lambda value:None), \
             patch.object(wrapper.gate,'inspect',lambda rows,states:gate.decide(rows,states,{},{})):
            wrapper.install()
            all_jobs,phase=wrapper.native.jobs_and_phase2()
            state={'jobs':{n:{'status':'PENDING'} for n in gate.EXPECTED}}
            wrapper.native.reconcile(state,all_jobs)
            assert 'aux03_e1' in reconciled and state['jobs']['aux03_e1']['adopted']
            assert {j['name'] for j in all_jobs}==set(gate.E0)
            assert len(all_jobs)==6 and not phase['selection_complete']
            wrapper.native.resources(state)
            assert all(t<wrapper.time.time()-90 for t in resource_snapshot[-1].values())
            assert Path(wrapper.native.__file__).resolve()==Path(wrapper.__file__).resolve()
        checks['native_reconciles_all_workers_before_filtering_new_allocations']=True
        checks['eight_free_cards_still_admit_only_six_e0_not_two_e1']=True
        checks['priority_uses_original_gpu_checks_without_90second_yield']=True
        checks['keeper_restarts_new_wrapper_entry']=True
    result=dict(status='PASS',utc=gate.utc(),checks=checks,gpu_started=False,remote_calls=False)
    gate.atomic(gate.HERE/'S43_PRIORITY_CPU_20261104.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
