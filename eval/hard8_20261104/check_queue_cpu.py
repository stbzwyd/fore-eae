"""CPU-only orchestration checks; mocked policy/SIM dispatch, no NVIDIA calls."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import campaign_queue as q
import report as report
import worker as worker
import append_bn43


def load_launcher():
    spec=importlib.util.spec_from_file_location('hard8_new_launcher_cpu',HERE/'launch_eval.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    checks={};plan=q.read(HERE/'PLAN.json');tasks=plan['tasks50']
    assert len(tasks)==8 and plan['e0_noise_replicates']==[0,1] and plan['e1_noise_replicates']==[0]
    with tempfile.TemporaryDirectory(prefix='queue_cpu_',dir=HERE) as folder:
        temp=Path(folder);early=temp/'early'
        with patch.object(q,'S43_PENDING',lambda:['S43_E0']):
            assert q.waiting_for_prior(early)['phase']=='WAIT_S43_NINE'
        with patch.object(q,'S43_PENDING',lambda:[]):
            assert q.waiting_for_prior(early)['phase']=='WAIT_UNSEEN16_CAPACITY'
            q.atomic(early/'runtime/CURRENT.json',{'phase':'RUNNING'})
            assert q.waiting_for_prior(early)['phase']=='WAIT_UNSEEN16_CAPACITY'
            starts=[]
            for i,gpu in enumerate([1,3,None]):
                path=early/f'runtime/jobs/j{i}/attempt0/STARTED.json';starts.append(path)
                q.atomic(path,dict(gpu=gpu,owner={'pid':100+i,'start_ticks':50+i}))
            with patch.object(q.base,'alive',lambda owner:owner.get('pid') in [100,101,102]):
                assert q.active_early_gpus(early)==[1,3]
                assert q.waiting_for_prior(early)['reason']=='UNSEEN16_USING_ITS_TWO_CARDS'
                q.atomic(starts[1].parent/'EXIT.json',{'returncode':0})
                assert q.waiting_for_prior(early)['phase']=='WAIT_UNSEEN16_CAPACITY'
            for phase in ('COMPLETE','COMPLETE_WITH_ERRORS','FAILED'):
                q.atomic(early/'runtime/CURRENT.json',{'phase':phase})
                assert q.waiting_for_prior(early)['phase']=='READY'
        checks['s43_then_protect_two_real_unseen_gpu_jobs_or_terminal']=True
        with patch.object(q.base,'SHARED',temp):
            c=q.Campaign(temp/'campaign',temp/'models.json',[0,1])
            with patch.object(q,'waiting_for_prior',side_effect=[{'phase':'WAIT_UNSEEN16_CAPACITY'},{'phase':'READY'}]),patch.object(q.time,'sleep',lambda n:None):
                c.await_priority()
            state=q.read(c.runtime/'CURRENT.json')
            assert state['phase']=='WAIT_UNSEEN16_CAPACITY' and state['owner']['pid']>0 and state['utc']
        checks['waiting_controller_retains_owner_and_heartbeat']=True
        assert q.Campaign.batch is q.base.Campaign.batch
        checks['reuses_two_lanes_durable_attempts_and_gpu_locks']=True
        with patch.object(q.base,'priority_pending',q.base.priority_pending):
            q.install_priority()
            assert q.base.Campaign.attempt.__globals__['priority_pending'] is q.hard_priority_pending
        checks['native_attempt_rechecks_priority_each_gpu_acquisition_pass']=True
        calls=[]
        for arm,expected in [('step','e0'),('fixed','e1')]:
            spec=temp/f'{arm}.json';q.atomic(spec,dict(arm=arm,scene_panel=str(temp/'panels'),tasks=[tasks[0]],out=str(temp/'worker_out')))
            fake_step=SimpleNamespace(main=lambda:calls.append('e0'))
            fake_eae=SimpleNamespace(main=lambda:calls.append('e1'))
            with patch.dict(sys.modules,{'step_eval':fake_step,'eae_run':fake_eae}), \
                 patch.object(worker,'check_panels',lambda root,tasks:None), \
                 patch.object(worker,'install_runtime',lambda out:calls.append('hard_installed')), \
                 patch.object(sys,'argv',['worker.py','--spec',str(spec),'--shard','0','--num-shards','1','--port','0']):
                worker.main()
            assert calls[-2:]==['hard_installed',expected]
        checks['hard_worker_dispatches_original_e0_and_e1']=True
        launcher=load_launcher();job=temp/'launch_job.json';out=temp/'paired/results/cpu'
        q.atomic(job,dict(out=str(out),task_config='demo_randomized',kind='e1'))
        captured={}
        def fake_spec(name,path):
            captured['module_name']=name;captured['module_path']=str(path)
            class Loader:
                def create_module(self,spec):return None
                def exec_module(self,module):
                    def main():
                        captured['e0_worker']=(module.EV/'step_eval.py').resolve()
                        captured['e1_worker']=(module.EV/'eae_run.py').resolve()
                        captured['policy_source']=(module.EV/'craft_h20_20261101').resolve()
                    module.main=main
            return importlib.util.spec_from_loader(name,Loader())
        import eae_launch
        with patch.object(launcher,'SHARED',temp),patch.object(launcher.socket,'gethostname',lambda:q.base.HOST), \
             patch.object(launcher.importlib.util,'spec_from_file_location',fake_spec), \
             patch.object(eae_launch,'Path',eae_launch.Path), \
             patch.object(sys,'argv',['launch_eval.py','--job',str(job),'--gpu','3']):
            launcher.main()
            assert eae_launch.Path('/tmp/eae_eval_cache')==out.parent.parent/'cache'
        assert captured['module_path']==str(q.SCALE/'launch_eval.py')
        assert captured['module_name']=='hard8_mature_launch_adapter'
        assert captured['e0_worker']==captured['e1_worker']==HERE/'worker.py'
        assert captured['policy_source']==q.E/'eval/craft_h20_20261101'
        checks['source_view_routes_to_hard_worker_without_self_import']=True
        checks['unchanged_policy_source_and_shared_cache']=True
        exposure={'models':{m:{'tasks_with_positive_cf':tasks[:-1]} for m in q.MODELS}}
        groups=report.hard_cohorts(plan,exposure,q.MODELS)
        assert 'old_models_common_cf_unseen16' not in groups and len([k for k in groups if k.startswith('hard_task/')])==8
        assert groups['fm42/actual_cf_unseen_tasks']==tasks[-1:]
        checks['hard_per_task_groups_use_actual_cf_exposure']=True
        # Two scenes verify pairing and missing-scene accounting while the
        # reported denominator remains all 8*20 planned scenes, not noise draws.
        jobs=[]
        for mi,model in enumerate(q.MODELS):
            dest=temp/'e1fixture'/model
            jobpath=temp/'e1jobs'/(model+'.json')
            q.atomic(jobpath,dict(name=f'hard_cpu_e1_{model}_task_r0',kind='e1',case=model,machine='h20-4',batch_id='hard_cpu',scene_manifest_sha256='fixture',
                tasks=tasks,episodes=list(range(20)),replicate=0,out=str(dest)))
            jobs.append({'job':str(jobpath)})
            for ep in (0,1):
                q.atomic(dest/tasks[0]/f'episode{ep:03d}'/'result.json',dict(complete=True,seed=620000000+ep,success=ep==0 or mi==1))
        q.atomic(temp/'paired/JOBS.json',{'jobs':jobs})
        with redirect_stdout(io.StringIO()):report.e1(argparse.Namespace(root=temp))
        summary=q.read(temp/'reports/e1/REPORT.json')
        assert all(v['expected']==160 and v['completed']==2 for v in summary['totals'].values())
        assert summary['paired']['n']==summary['paired']['n_scenes']==2
        assert summary['paired']['delta_vs_first']['bottleneck42']==.5
        checks['e1_expected160_pairing_and_missing_not_zero']=True
        frozen = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  [temp/'paired/JOBS.json',temp/'reports/e1/REPORT.json',*[Path(j['job']) for j in jobs]]}
        addition=append_bn43.prepare(temp)
        assert addition['added_jobs']==1
        combined=q.read(temp/append_bn43.COMBINED/'JOBS.json')['jobs']
        assert combined[:len(jobs)]==jobs and len(combined)==len(jobs)+1
        new=q.read(combined[-1]['job']);old=q.read(jobs[-1]['job'])
        changed={'name','case','checkpoint','service','out','port_base','checkpoint_receipt','checkpoint_layout','training_seed'}
        assert {k:v for k,v in new.items() if k not in changed} == {k:v for k,v in old.items() if k not in changed}
        assert new['case']=='bottleneck43' and new['replicate']==0 and new['training_seed']==43
        q.atomic(Path(new['out'])/tasks[0]/'episode000/result.json',dict(complete=True,seed=620000000,success=True))
        with redirect_stdout(io.StringIO()):report.e1(argparse.Namespace(root=temp,include_bn43=True))
        triple=q.read(temp/'reports/with_bn43_20261105/e1/REPORT.json')
        assert triple['models']==['fm42','bottleneck42','bottleneck43'] and triple['paired']['n']==1
        assert triple['totals']['bottleneck43']['expected']==160 and triple['totals']['bottleneck43']['completed']==1
        assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p,digest in frozen.items())
        assert append_bn43.prepare(temp)==addition  # Idempotent, preserving all frozen files.
        checks['bn43_sidecar_reuses_frozen_jobs_and_reports_three_model_common_intersection']=True
        with patch.object(q.base,'SHARED',temp):
            c=q.Campaign(temp/'terminal_campaign',temp/'models.json',[0,1])
            q.atomic(c.runtime/'CURRENT.json',dict(phase='COMPLETE'))
            actions=[]
            with patch.object(q.socket,'gethostname',lambda:q.base.HOST), \
                 patch.object(c,'await_priority',lambda:actions.append('priority')), \
                 patch.object(c,'run_bn43_addition',lambda:actions.append('addition')):
                c.run()
            assert actions==['priority','addition']
        checks['completed_campaign_runs_only_addition_not_scenes_or_baselines']=True
        pooldir=q.E/'eval/gpu_pool_20261104';sys.path.insert(0,str(pooldir))
        poolspec=importlib.util.spec_from_file_location('_hard8_pool_cpu',pooldir/'h20_dispatch.py')
        pool=importlib.util.module_from_spec(poolspec);poolspec.loader.exec_module(pool)
        pool.ARGS=SimpleNamespace(hard_root=temp)
        assert pool.hard_addition_pending()
        q.atomic(temp/append_bn43.ADDITION/'ALL_TERMINAL.json',dict(status='COMPLETE'))
        assert not pool.hard_addition_pending() and not append_bn43.pending(temp)
        checks['pool_addition_readiness_closes_after_finite_terminal_receipt']=True
    value=dict(status='PASS',checks=checks,gpu_started=False,remote_calls=False,
               e0_replicates_reported_separately_not_independent_training_seeds=True)
    q.atomic(HERE/'QUEUE_CPU_CHECK.json',value)
    print(json.dumps(value,indent=2))


if __name__=='__main__':main()
