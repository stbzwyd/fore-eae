"""Read-only board contracts: steps, GPU identity, freshness and stage reset."""
import copy
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import coverage_probe
import dashboard

NOW = dt.datetime(2026, 11, 9, 4, tzinfo=dt.timezone.utc).timestamp()


def stamp(offset=0):
    return dt.datetime.fromtimestamp(NOW+offset, dt.timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def job():
    return dict(name='curve4_20261109_bn_s42', group='A', model='bottleneck',
                dataset='curve4', seed=42, priority=1, query_count=32)


def running_job():
    return dict(job(), status='STARTED', host='dsw-256310-866b558db4-kvnfm',
        gpus=[0,1,2,3], gpu_verified_indices=[0,1,2,3], heartbeat_utc=stamp(-10),
        started_utc=stamp(-300), phase='RUNNING_smoke50', stage='smoke50', total=50,
        current_child={'pid':100,'start_ticks':2}, started_runner={'pid':100,'start_ticks':2},
        trainer_pid=101, metrics={'step':20,'utc':stamp(-5),'finite':True})


def snapshot(value, remote_error=False):
    return {'observed_utc': stamp(), 'native': {'h20-4': {
        'observed_utc': stamp(), 'connection_error': 'disconnected' if remote_error else None,
        'coverage_training': {'observed_utc':stamp(), 'jobs':[value]}}}}


class CoverageDashboardTests(unittest.TestCase):
    def test_shared_files_match_trainer_pid_and_ignore_prior_attempt_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            root, shared = Path(temp)/'E', Path(temp)/'S'
            write(root/coverage_probe.REL/'REGISTRY.json', {'jobs':[job()]})
            folder = root/coverage_probe.REL/'runtime/jobs'/job()['name']
            stage = folder/'jobs/smoke50'
            write(folder/'ASSIGNED.json', {'host':'node','gpus':[2,5], 'utc':stamp(-300)})
            write(folder/'CURRENT.json', {'phase':'RUNNING_smoke50','utc':stamp(-10),
                'child':{'pid':10},'cards':{'2':['2','GPU-A','80000','20000'],
                '5':['5','GPU-B','80000','20000'],'6':['6','GPU-C','80000','50000']},
                'compute_apps':'11, GPU-A\n11, GPU-B\n999, GPU-C\n'})
            write(stage/'STARTED.json', {'started_utc':stamp(-300),'owner':{'pid':10}})
            write(stage/'TRAINER_PID.json', {'pid':11})
            metrics = shared/coverage_probe.REL/'runtime/metrics'
            write(metrics/(job()['name']+'_s1_smoke50_old')/'STEP.json', {'step':50,'utc':stamp(-600)})
            write(metrics/(job()['name']+'_s1_smoke50_new')/'STEP.json', {'step':12,'utc':stamp(-5)})
            result = coverage_probe.collect(root, shared)
            row = result['jobs'][0]
            self.assertEqual(row['metrics']['step'], 12)
            self.assertEqual(row['gpu_verified_indices'], [2,5])
            self.assertEqual(row['status'], 'STARTED')
            write(stage/'TERMINAL.json', {'status':'COMPLETE'})
            next_row = coverage_probe.collect(root, shared)['jobs'][0]
            self.assertEqual(next_row['stage'], 's1')
            self.assertEqual(next_row['status'], 'TRANSITION')
            self.assertEqual(next_row['metrics'], {})

    def test_real_step_and_gpu_match_is_running(self):
        active, unknown, queued = dashboard.coverage_rows(snapshot(running_job()), NOW)
        self.assertEqual(len(active), 1)
        self.assertFalse(unknown or queued)
        self.assertEqual(active[0]['workload'], 'train')
        self.assertEqual(active[0]['host'], 'h20-3')
        self.assertIn('20/50', active[0]['progress'])

    def test_initialization_is_not_training_updates(self):
        row = running_job(); row['metrics']={}; row['gpu_verified_indices']=[]
        value = snapshot(row)
        active, unknown, _ = dashboard.coverage_rows(value, NOW)
        self.assertEqual(active[0]['workload'], 'train_init')
        self.assertFalse(unknown)
        board = dashboard.render(value, NOW)
        self.assertIn('训练更新 0 项，训练初始化 1 项', board)
        self.assertIn('尚无训练更新记录', board)

    def test_container_pid_mismatch_requires_fresh_step_and_active_allocated_cards(self):
        row=running_job(); row['gpu_verified_indices']=[]
        row['allocated_active_gpu_indices']=[0,1,2,3]
        active,unknown,_=dashboard.coverage_rows(snapshot(row),NOW)
        self.assertEqual(active[0]['workload'],'train')
        self.assertIn('GPU PID未直接匹配',active[0]['progress'])
        self.assertFalse(unknown)
        row['metrics']['utc']=stamp(-1000)
        active,unknown,_=dashboard.coverage_rows(snapshot(row),NOW)
        self.assertFalse(active)
        self.assertTrue(unknown)

    def test_stale_transport_or_heartbeat_or_wrong_pid_not_running(self):
        variants = [(running_job(),True)]
        for key, value in [('heartbeat_utc',stamp(-1000)), ('gpu_verified_indices',[]),
                           ('current_child',{'pid':999})]:
            row = running_job(); row[key]=value; variants.append((row,False))
        row=running_job(); row['metrics']['utc']=stamp(-1000); variants.append((row,False))
        for row, error in variants:
            active, unknown, _ = dashboard.coverage_rows(snapshot(row,error),NOW)
            self.assertFalse(active)
            self.assertEqual(len(unknown),1)

    def test_queued_and_complete_not_active(self):
        value={'coverage_training':{'observed_utc':stamp(),'jobs':[
            dict(job(),status='QUEUED'),dict(job(),name='finished',status='COMPLETE')]}}
        active,unknown,queued=dashboard.coverage_rows(value,NOW)
        self.assertFalse(active or unknown)
        self.assertEqual(len(queued),1)
        self.assertIn('不预设曲线单调',queued[0][2])

    def test_failure_remains_visible_without_gpu_claim(self):
        row=running_job();row.update(status='FAILED',error='out of memory')
        active,unknown,_=dashboard.coverage_rows(snapshot(row),NOW)
        self.assertFalse(active)
        self.assertIn('out of memory',unknown[0]['eta'])

    def test_one_remote_call_no_extra_probe_process(self):
        response=type('Response',(),{'returncode':0,'stdout':'{"jobs":[]}','stderr':''})()
        with mock.patch.object(dashboard.subprocess,'run',return_value=response) as run, \
             mock.patch.object(dashboard,'atomic'):
            dashboard.get_remote()
        self.assertEqual(run.call_count,1)
        argv=run.call_args.args[0]
        self.assertEqual(argv[1],'h20-4')
        command=dashboard.shlex.split(argv[-1])
        self.assertEqual(command[:2],['python3','-c'])
        compile(command[2],'<remote-payload>','exec')
        self.assertIn('coverage_training',command[2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
