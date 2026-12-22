"""CPU-only fixtures: never run a real trainer or query a physical GPU."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'training/motion_training_20261026/queue.py'
spec=importlib.util.spec_from_file_location('motion_queue',SOURCE)
queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
PLAN=queue.read(SOURCE.parent/'plan.json')

class StopLoop(BaseException):pass

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='cpu_test_',dir=SOURCE.parent);self.root=Path(self.tmp.name)
        self.here=self.root/'training/motion_training_20261026';self.here.mkdir(parents=True)
        self.patch=mock.patch.multiple(queue,ROOT=self.root,HERE=self.here);self.patch.start()
        self.q=queue.Queue(copy.deepcopy(PLAN))
    def tearDown(self):self.patch.stop();self.tmp.cleanup()
    def write(self,p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v));return p
    def test_default_is_stdlib_plan_no_training_or_gpu_calls(self):
        code='import runpy,subprocess,sys; subprocess.run=lambda *a,**k:(_ for _ in ()).throw(AssertionError("GPU call")); subprocess.Popen=subprocess.run; sys.argv=[sys.argv[1]]; runpy.run_path(sys.argv[0],run_name="__main__")'
        result=subprocess.run([sys.executable,'-S','-c',code,str(SOURCE)],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout)['status'],'PLAN_ONLY')
    def test_host_is_checked_before_any_resource_or_data_mutation(self):
        with mock.patch.object(queue.socket,'gethostname',return_value='A100'),mock.patch.object(self.q,'reserve_gpus',side_effect=AssertionError('forbidden')):
            with self.assertRaises(queue.Review):self.q.run()
        self.assertEqual(list(self.here.iterdir()),[])
    def test_raw_pass_never_releases_until_verified_true(self):
        path=self.write(self.here/'READY.json',dict(status='PASS'))
        with self.assertRaises(queue.Wait):self.q.verified(path)
        path.write_text('{"status":"PASS","verified":true}')
        self.assertTrue(self.q.verified(path)['verified'])
    def test_missing_ready_blocks_before_hash_gpu_and_training(self):
        with mock.patch.object(self.q,'pins',side_effect=AssertionError('hash too early')),mock.patch.object(self.q,'reserve_gpus',side_effect=AssertionError('GPU too early')):
            with self.assertRaises(queue.Wait):self.q.make_release()
    def test_adoption_precedes_all_gpu_and_data_gates(self):
        with mock.patch.object(queue.socket,'gethostname',return_value=queue.EXPECTED_HOST),mock.patch.object(self.q,'adopt_active',side_effect=[True,StopLoop]),mock.patch.object(self.q,'reserve_gpus') as gpu,mock.patch.object(self.q,'make_release') as data:
            with self.assertRaises(StopLoop):self.q.run()
        gpu.assert_not_called();data.assert_not_called()
    def test_fork_before_state_window_discovers_exact_runner(self):
        name='motion_data_smoke_s42';argv=self.q.smoke_argv();self.q.command(name,argv)
        old=dict(pid=777,ticks=10,uid=os.getuid(),argv=['fixture'])
        with mock.patch.object(queue,'find_exact',return_value=old),mock.patch.object(self.q,'child') as child:
            self.assertTrue(self.q.adopt_active())
        child.assert_called_once_with(name,argv,smoke=True)
        self.assertEqual(self.q.state['jobs'][name]['identity'],old)
    def test_finished_pending_child_is_recovered_before_idle_gate(self):
        name='motion_data_smoke_s42';argv=self.q.smoke_argv();self.q.command(name,argv)
        self.q.state['jobs'][name]=dict(status='RUNNING')
        self.write(self.here/'jobs'/name/'EXIT.json',dict(returncode=0))
        with mock.patch.object(queue,'find_exact',return_value=None),mock.patch.object(self.q,'child') as child:
            self.assertTrue(self.q.adopt_active())
        child.assert_called_once()
    def test_stale_attempt_is_failed_never_relaunched(self):
        name='motion_data_smoke_s42';self.q.command(name,self.q.smoke_argv());self.q.state['jobs'][name]=dict(status='LAUNCHING')
        with mock.patch.object(queue,'find_exact',return_value=None),mock.patch.object(queue.subprocess,'Popen',side_effect=AssertionError('no retry')):
            self.assertTrue(self.q.adopt_active())
        self.assertEqual(self.q.state['jobs'][name]['status'],'FAILED')
    def test_smoke_failure_blocks_every_production_and_releases_locks(self):
        self.q.state['jobs']['motion_data_smoke_s42']=dict(status='FAILED');handle=mock.Mock();self.q.locks=[handle]
        with mock.patch.object(queue.socket,'gethostname',return_value=queue.EXPECTED_HOST),mock.patch.object(self.q,'adopt_active',return_value=False),mock.patch.object(queue.time,'sleep',side_effect=StopLoop),mock.patch.object(self.q,'child') as child:
            with self.assertRaises(StopLoop):self.q.run()
        child.assert_not_called();handle.close.assert_called_once();self.assertEqual(self.q.state['phase'],'BLOCKED_SMOKE_FAILED')
    def test_terminal_complete_keeps_heartbeat_without_restarts_or_reservation(self):
        for r in PLAN['recipes']:self.q.state['jobs'][r['name']]=dict(status='COMPLETE')
        with mock.patch.object(queue.socket,'gethostname',return_value=queue.EXPECTED_HOST),mock.patch.object(self.q,'adopt_active',return_value=False),mock.patch.object(queue.time,'sleep',side_effect=StopLoop),mock.patch.object(self.q,'reserve_gpus') as gpu:
            with self.assertRaises(StopLoop):self.q.run()
        gpu.assert_not_called();self.assertEqual(self.q.state['phase'],'COMPLETE')
    def test_nan_oom_and_exception_are_explicit_failures(self):
        path=self.here/'log'
        for text in ('Step 0: loss=nan','Step 1: loss=inf','CUDA_ERROR_OUT_OF_MEMORY','Traceback (most recent call last):'):
            path.write_text(text)
            with self.subTest(text=text),self.assertRaises(queue.Review):queue.metrics(path)
        path.write_text('Initializing data loader for 16 minutes\nStep 0: loss=0.25, grad_norm=1.0')
        self.assertEqual(queue.metrics(path)[0]['loss'],.25)
    def test_pid_reuse_before_or_after_pidfd_never_sends_signal(self):
        old=dict(pid=777,ticks=10,uid=os.getuid(),argv=['fixture'])
        with mock.patch.object(queue,'same',return_value=False),mock.patch.object(queue.os,'pidfd_open') as opened:
            self.assertFalse(queue.signal_exact(old,signal.SIGTERM));opened.assert_not_called()
        with mock.patch.object(queue,'same',side_effect=[True,False]),mock.patch.object(queue.os,'pidfd_open',return_value=99),mock.patch.object(queue.os,'close'),mock.patch.object(queue.signal,'pidfd_send_signal') as sent:
            self.assertFalse(queue.signal_exact(old,signal.SIGTERM));sent.assert_not_called()
    def test_stop_tree_refuses_changed_root_identity(self):
        with mock.patch.object(queue,'same',return_value=False),mock.patch.object(queue.signal,'pidfd_send_signal') as sent:
            with self.assertRaises(queue.Review):queue.stop_tree(dict(pid=1,uid=os.getuid()))
        sent.assert_not_called()
    def test_hash_progress_updates_heartbeat_while_reading(self):
        path=self.here/'payload';path.write_bytes(b'fixture')
        callback=mock.Mock();self.assertEqual(queue.digest(path,callback),queue.digest(path));callback.assert_called_once_with(str(path),7)
    def test_smoke_is_fresh_b0_fifty_steps_and_production_is_unchanged(self):
        before=copy.deepcopy(self.q.plan);argv=self.q.smoke_argv()
        self.assertEqual(argv[-2:],['--smoke-steps','50']);self.assertIn('/30000/params',argv[argv.index('--init-params')+1])
        self.assertNotIn('--resume',argv);self.assertEqual(self.q.plan,before)
    def test_changed_release_source_or_unverified_release_is_rejected(self):
        with self.assertRaises(queue.Review):self.q.validate_release(dict(status='PASS'))
        self.write(self.here/'plan.json',{'changed':True})
        with self.assertRaises(queue.Review):self.q.validate_release(dict(status='PASS',verified=True,plan_sha256='wrong'))
    def test_cf_requires_exact_descriptor_and_four_full_file_hashes(self):
        folder=self.here/'cf';folder.mkdir()
        files={}
        for name in ('images.npy','state.npy','segments.json','summary.json'):
            path=folder/name;path.write_bytes(name.encode());files[name]=dict(bytes=path.stat().st_size,sha256=queue.digest(path))
        ready=self.write(folder/'DATA_READY.json',dict(status='PASS',verified=True,data_id='fixture',files=files))
        descriptor=self.write(self.root/'transfers/h20_training_public_20261026/data_descriptors/fixture.json',dict(files=files))
        self.assertTrue(self.q.cf(ready,queue.digest(descriptor))['verified'])
        (folder/'state.npy').write_bytes(b'corruption')
        with self.assertRaises(queue.Review):self.q.cf(ready,queue.digest(descriptor))
    def test_failed_production_entry_is_preserved_without_retry(self):
        name=PLAN['recipes'][0]['name'];self.q.state['jobs'][name]=dict(status='FAILED',error='fixture failure')
        with mock.patch.object(queue.subprocess,'Popen',side_effect=AssertionError('no retry')):
            value=self.q.child(name,PLAN['recipes'][0]['argv'])
        self.assertEqual(value['error'],'fixture failure')
    def test_nan_stops_only_pinned_trainer_and_marks_failed(self):
        recipe=PLAN['recipes'][0];name=recipe['name'];self.q.command(name,recipe['argv'])
        log=self.root/'logs'/('train_'+name+'_20261026.log');log.parent.mkdir();log.write_text('Step 0: loss=nan')
        old=dict(pid=777,ticks=10,uid=os.getuid(),argv=['fixture'])
        with mock.patch.object(queue,'find_exact',return_value=old),mock.patch.object(queue,'same',return_value=True),mock.patch.object(queue,'stop_tree') as stopped,mock.patch.object(queue.subprocess,'Popen',side_effect=AssertionError('must adopt')):
            result=self.q.child(name,recipe['argv'])
        self.assertEqual(result['status'],'FAILED');stopped.assert_called_once_with(old)
    def test_completed_smoke_is_not_repeated_when_summary_flag_is_missing(self):
        self.q.state['smoke']=None;self.q.state['jobs']['motion_data_smoke_s42']=dict(status='COMPLETE')
        first=PLAN['recipes'][0];self.q.state['jobs'][first['name']]=dict(status='COMPLETE')
        self.write(self.here/'RELEASE.json',dict(status='fixture'))
        with mock.patch.object(queue.socket,'gethostname',return_value=queue.EXPECTED_HOST),mock.patch.object(self.q,'adopt_active',return_value=False),mock.patch.object(self.q,'validate_release'),mock.patch.object(self.q,'retire_idle_evaluation'),mock.patch.object(self.q,'reserve_gpus',return_value=True),mock.patch.object(self.q,'child',side_effect=StopLoop) as child:
            with self.assertRaises(StopLoop):self.q.run()
        child.assert_called_once_with(PLAN['recipes'][1]['name'],PLAN['recipes'][1]['argv'])
    def test_evaluation_gate_blocks_expensive_hashing_and_gpu_queries(self):
        with mock.patch.object(queue.socket,'gethostname',return_value=queue.EXPECTED_HOST),mock.patch.object(self.q,'adopt_active',return_value=False),mock.patch.object(self.q,'verified',return_value={'verified':True}),mock.patch.object(self.q,'finalize_base'),mock.patch.object(self.q,'evaluation_finished',return_value=False),mock.patch.object(self.q,'make_release') as hashed,mock.patch.object(self.q,'reserve_gpus') as gpu,mock.patch.object(queue.time,'sleep',side_effect=StopLoop):
            with self.assertRaises(StopLoop):self.q.run()
        hashed.assert_not_called();gpu.assert_not_called()
    def test_partial_evaluation_claims_never_release_resources(self):
        base=self.root/'validation/recovery_20261026'
        for slot in ('h203a','h203b'):
            self.write(base/'deploy'/(slot+'.json'),[dict(name=slot+'_job')])
            self.write(base/'job_claims'/(slot+'_job.json'),dict(status='COMPLETE'))
            self.write(base/slot/'heartbeat.json',dict(phase='queue_complete',active=None))
        self.assertTrue(self.q.evaluation_finished())
        self.write(base/'job_claims/h203b_job.json',dict(status='FAILED',error='fixture environment failure'))
        self.assertTrue(self.q.evaluation_finished())
        self.assertFalse(self.q.state['evaluation_terminal_failures'][0]['scientific_result_complete'])
        self.write(base/'job_claims/h203b_job.json',dict(status='RUNNING'))
        self.assertFalse(self.q.evaluation_finished())
        with mock.patch.object(queue,'signal_exact') as sent:
            with self.assertRaises(queue.Wait):self.q.retire_idle_evaluation()
        sent.assert_not_called()
    def audit_fixture(self):
        job=self.here/'jobs/smoke';directory=job/'mixed_data';cf=self.here/'fixture_cf';cf.mkdir()
        (cf/'segments.json').write_text(json.dumps([dict(lo=0,hi=73955,kind='true',variant='true'),dict(lo=73955,hi=73956,kind='true',variant='motion_true'),dict(lo=73956,hi=82800,kind='motion',variant='motion_alternative')]))
        argv=self.q.plan['recipes'][1]['argv'];argv[argv.index('--cf-demos')+1]=str(cf)
        observer=dict(protocol='motion_smoke_returned_batches_v1',audit_sha256=queue.PINS['training/motion_smoke_audit.py'],base_frames=549787,cf_frames=82800,mixture_length=round(549787/.75),cf_path=str(cf),cf_segments_sha256=queue.digest(cf/'segments.json'),rng_calls_added=0,sampler_unchanged=True)
        self.write(directory/'observer.json',observer)
        rows=[dict(batch_index=i,indices=[0,549787+73955,549787+73956],batch_size=3,branch_counts={'base':1,'cf':2},cf_kind_counts={'motion':1,'true':1},motion_kind_counts={'push':1,'grasp':1},monotonic_ns=i*10**9) for i in range(51)]
        self.audit_rows(directory,rows)
        return job,directory,rows
    def audit_rows(self,directory,rows):
        (directory/'consumed.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    def test_smoke_binds_first_fifty_consumed_batches_and_excludes_unused51(self):
        job,directory,rows=self.audit_fixture();value=self.q.smoke_evidence(job)
        self.assertEqual(value['branch_counts'],{'base':50,'cf':100});self.assertEqual(value['updated_batches'],50)
        self.assertEqual(value['timing']['mean_update_and_next_batch_s'],1)
        for row in rows[:50]:row['motion_kind_counts']={'grasp':1}
        self.audit_rows(directory,rows)
        with self.assertRaises(queue.Review):self.q.smoke_evidence(job)
    def test_prefetched_or_truncated_batch_receipts_do_not_pass_smoke(self):
        job,directory,rows=self.audit_fixture();self.audit_rows(directory,rows[:49])
        with self.assertRaises(queue.Review):self.q.smoke_evidence(job)
        rows[0]['batch_index']=1;self.audit_rows(directory,rows)
        with self.assertRaises(queue.Review):self.q.smoke_evidence(job)
    def test_motion_counter_is_recomputed_from_frozen_cf_indices(self):
        job,directory,rows=self.audit_fixture();rows[0]['motion_kind_counts']={'push':2}
        self.audit_rows(directory,rows)
        with self.assertRaises(queue.Review):self.q.smoke_evidence(job)
    def test_eight_gpu_idle_gate_rejects_unknown_graphics_and_wrong_model(self):
        base=self.root/'validation/recovery_20261026';base.mkdir(parents=True)
        rows='\n'.join(f'{i}, NVIDIA H20, 0' for i in range(8))
        graphics='<nvidia_smi_log><gpu><processes><process_info><type>G</type></process_info></processes></gpu></nvidia_smi_log>'
        with mock.patch.object(queue.subprocess,'run',side_effect=[SimpleNamespace(stdout=rows),SimpleNamespace(stdout=''),SimpleNamespace(stdout=graphics)]):
            self.assertFalse(self.q.reserve_gpus())
        with mock.patch.object(queue.subprocess,'run',side_effect=[SimpleNamespace(stdout=rows.replace('H20','A100')),SimpleNamespace(stdout='')]):
            with self.assertRaises(queue.Review):self.q.reserve_gpus()
        empty='<nvidia_smi_log>'+''.join('<gpu><processes/></gpu>' for _ in range(8))+'</nvidia_smi_log>'
        with mock.patch.object(queue.subprocess,'run',side_effect=[SimpleNamespace(stdout=rows),SimpleNamespace(stdout=''),SimpleNamespace(stdout=empty)]):
            self.assertTrue(self.q.reserve_gpus())
        self.assertEqual(len(self.q.locks),8)
        for handle in self.q.locks:handle.close()
        self.q.locks=[]
    def test_cpu_fixture_runner_has_durable_exit_and_never_runs_twice(self):
        job=self.here/'jobs/cpu_fixture';job.mkdir(parents=True);command=job/'command.json'
        log=job/'fixture.log';self.write(command,dict(argv=[sys.executable,'-c','print("CPU fixture only")'],log=str(log)))
        runner=SOURCE.parent/'trainer_runner.py'
        result=subprocess.run([sys.executable,'-S',str(runner),'--job-file',str(command)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        receipt=queue.read(job/'EXIT.json');self.assertEqual(receipt['returncode'],0);self.assertEqual(receipt['command_sha256'],queue.digest(command))
        before=log.read_bytes();again=subprocess.run([sys.executable,'-S',str(runner),'--job-file',str(command)],capture_output=True,text=True)
        self.assertNotEqual(again.returncode,0);self.assertEqual(log.read_bytes(),before)

if __name__=='__main__':unittest.main(verbosity=2)
