"""CPU-only behavior and process-identity boundaries for all-PCC early guard."""
import argparse
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import g4_early_watch as w


ARM = 'ctrlpcc_ns03_s42'


def data(fm=1., e=1., ratio=.5):
    return dict(fm_loss=fm, pc_e_true=e, pc_logratio=ratio, grad_norm=1.)


def process_fixture(arm=ARM, script=None):
    script = script or w.QUEUE_SCRIPTS[1]
    uid = os.getuid()
    command = ['/env/bin/python', '-u', 'eae_config.py', '--mode', 'train', '--exp-name', 'g4_'+arm]
    queue = dict(pid=40001, ppid=1, start_ticks=10001, uid=uid, state='S', cwd=str(w.RUN),
                 argv=['bash', str(script), '--run'])
    watcher = dict(pid=40002, ppid=40001, start_ticks=10002, uid=uid, state='S', cwd=str(w.RUN/'training'),
                   argv=['/env/bin/python', '-u', str(w.WATCHER), '--log', str(w.RUN/'logs'/f'train_g4_{arm}.log'),
                         '--reference', str(w.REFERENCES['v2']), '--', *command])
    child = dict(pid=40003, ppid=40002, start_ticks=10003, uid=uid, state='S', cwd=str(w.RUN/'training'), argv=command)
    claim = dict(arm=arm, exp='g4_'+arm, queue_pid=40001, status='training')
    kwargs = dict(arm=arm, queue_pid=40001, queue_ticks=10001, queue_script=script, uid=uid)
    return queue, watcher, child, claim, kwargs


def identity(fixture):
    queue, watcher, child, claim, kwargs = fixture
    return w.verify_identity(queue, watcher, child, claim, child['pid'], **kwargs)


class Rules(unittest.TestCase):
    def test_reference_mapping_all_pcc(self):
        for arm in ('ctrlpcc_s42', 'ctrlpcc_ns03_s43', 'ctrlpcc_allfr_ns03_s42'):
            self.assertEqual(w.reference_name(arm), 'ctrl')
        for arm in ('v2pcc_ns03_s42', 'v2pcc_nosib_ns03_s42', 'v2pcc_r3_ns03_s42', 'v2pcc_w03_s42'):
            self.assertEqual(w.reference_name(arm), 'v2')
        for arm in ('v2_s43', 'v2cknce_s42', '../ctrlpcc'):
            with self.assertRaises(w.Refuse): w.reference_name(arm)

    def test_fm_starts_at_300_strict_threshold(self):
        observed = {100: data(), 200: data(fm=100), 300: data(fm=1.5)}
        refs = {200: data(), 300: data()}
        self.assertEqual(w.health_violations(observed, refs), [])
        observed[300]['fm_loss'] = 1.5001
        result = w.health_violations(observed, refs)
        self.assertEqual([(r['kind'], r['step']) for r in result], [('fm_above_reference_1_5', 300)])

    def test_missing_reference_no_interpolation(self):
        self.assertEqual(w.health_violations({100: data(), 300: data(fm=100)}, {200: data(), 400: data()}), [])

    def test_e_true_uses_step100_not_step0(self):
        observed = {0: data(e=1000), 100: data(e=2), 200: data(e=6)}
        self.assertEqual(w.health_violations(observed, {}), [])
        observed[200]['pc_e_true'] = 6.001
        result = w.health_violations(observed, {})
        self.assertEqual(result[0]['kind'], 'e_true_above_baseline_3')
        self.assertEqual(result[0]['baseline_pc_e_true'], 2)

    def test_missing_baseline_not_replaced_with_step0(self):
        self.assertEqual(w.health_violations({0: data(e=.01), 300: data(e=100)}, {}), [])

    def test_grad_three_records_and_boundary(self):
        observed = {0: dict(grad_norm=5.01), 100: dict(grad_norm=6), 200: dict(grad_norm=7)}
        self.assertEqual(w.health_violations(observed, {})[0]['kind'], 'grad_norm_above_5_three_records')
        observed[100]['grad_norm'] = 5
        self.assertEqual(w.health_violations(observed, {}), [])

    def test_grad_missing_step_breaks_consecutive(self):
        observed = {100: dict(grad_norm=6), 300: dict(grad_norm=6), 400: dict(grad_norm=6)}
        self.assertEqual(w.health_violations(observed, {}), [])

    def test_grad_missing_metric_or_nan_breaks_consecutive(self):
        for value in ({}, dict(grad_norm=math.nan)):
            observed = {100: dict(grad_norm=6), 200: value, 300: dict(grad_norm=6)}
            self.assertEqual(w.health_violations(observed, {}), [])

    def test_ns03_green_inclusive_boundaries(self):
        result = w.milestone(ARM, {100: data(e=2), 1000: data(fm=1.3, e=3, ratio=.5)}, {1000: data()}, 1000)
        self.assertEqual(result['status'], 'GREEN')
        self.assertFalse(result['stop'])
        self.assertTrue(all(result['checks'].values()))

    def test_ns03_all_three_requirements_and_red_advisory(self):
        for changed in (dict(ratio=.499), dict(fm=1.301), dict(e=3.001)):
            current = dict(fm=1.3, e=3., ratio=.5); current.update(changed)
            observed = {100: data(e=2), 1000: data(**current)}
            result = w.milestone(ARM, observed, {1000: data()}, 1000)
            self.assertEqual(result['status'], 'RED')
            self.assertFalse(result['stop'])
            self.assertEqual(w.health_violations(observed, {1000: data()}), [])

    def test_ns03_missing_values_wait(self):
        for observed, refs in (({1000: data()}, {1000: data()}), ({100: data(), 1000: data()}, {}),
                               ({100: data(), 1000: {'fm_loss': 1, 'pc_e_true': 1}}, {1000: data()})):
            self.assertEqual(w.milestone(ARM, observed, refs, 1000)['status'], 'WAITING')

    def test_legacy_milestone_is_report_only(self):
        self.assertEqual(w.milestone('ctrlpcc_s42', {100: data(), 1000: data()}, {1000: data()}, 1000)['status'], 'REPORT_ONLY')

    def test_per_step_requires_complete_100(self):
        observed = {i: data() for i in range(1, 301)}
        self.assertIsNotNone(w.window(observed, 300, 'per_step'))
        del observed[250]
        self.assertIsNone(w.window(observed, 300, 'per_step'))
        self.assertEqual(w.health_violations(observed, {300: data(fm=.01)}, 'per_step'), [])

    def test_partial_log_and_health_tail_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'log'
            path.write_text('Step 100: fm_loss=1.0, pc_e_true=1.0\nStep 300: fm_loss=999')
            self.assertEqual(set(w.records(path)), {100})
            path.write_text(json.dumps(dict(step=100, metrics={}, child_pid=123))+'\n{"step":300')
            rows, issues = w.health_records(path)
            self.assertEqual([r['step'] for r in rows], [100]); self.assertEqual(issues, [])
            path.write_text(path.read_text()+'\n')
            self.assertTrue(w.health_records(path)[1])

    def test_retained_health_supplies_real_missing_step100(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp)/'train.log'
            log.write_text('Step 300: fm_loss=2, pc_e_true=4\n')
            health = log.with_suffix('.health.jsonl')
            health.write_text(json.dumps(dict(step=100, metrics=data(), child_pid=123))+'\n')
            merged, issues, sources = w.training_records(log)
            self.assertEqual(issues, [])
            self.assertEqual(merged[100]['pc_e_true'], 1)
            self.assertEqual(sources['health_steps'], [100])
            self.assertIn('e_true_above_baseline_3', [v['kind'] for v in w.health_violations(merged, {})])
            health.write_text(health.read_text()+'{"step":200')
            _, issues, sources = w.training_records(log)
            self.assertEqual(issues, [])
            self.assertTrue(sources['health_trailing_partial'])
            self.assertEqual(sources['missing_expected_records'], [200])
            self.assertEqual(sources['step_sources']['100'], ['health'])

    def test_conflicting_actual_sources_mark_audit_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp)/'train.log'; log.write_text('Step 100: fm_loss=1\n')
            log.with_suffix('.health.jsonl').write_text(json.dumps(dict(step=100, metrics=data(fm=2), child_pid=123))+'\n')
            self.assertTrue(w.training_records(log)[1])


class Identity(unittest.TestCase):
    def test_new_queue_and_nonlegacy_pid_valid(self):
        result = identity(process_fixture())
        self.assertEqual(result['queue']['pid'], 40001)
        self.assertIn('argv', result['child'])

    def test_old_queue_valid(self):
        identity(process_fixture(script=w.QUEUE_SCRIPTS[0]))

    def test_wrong_uid_any_process_refused(self):
        for index in range(3):
            fixture = process_fixture(); fixture[index]['uid'] += 1
            with self.assertRaises(w.Refuse): identity(fixture)

    def test_queue_pid_ticks_script_mode_refused(self):
        changes = [('pid', 9), ('start_ticks', 9), ('argv', ['bash', '/tmp/queue.sh', '--run']),
                   ('argv', ['bash', str(w.QUEUE_SCRIPTS[1])])]
        for key, value in changes:
            fixture = process_fixture(); fixture[0][key] = value
            with self.assertRaises(w.Refuse): identity(fixture)

    def test_claim_identity_or_inactive_refused(self):
        for key, value in [('arm', 'other'), ('exp', 'g4_other'), ('queue_pid', 9), ('status', 'complete')]:
            fixture = process_fixture(); fixture[3][key] = value
            with self.assertRaises(w.Refuse): identity(fixture)

    def test_watcher_parent_log_or_script_refused(self):
        for mutation in ('parent', 'log', 'script'):
            fixture = process_fixture(); watcher = fixture[1]
            if mutation == 'parent': watcher['ppid'] = 9
            elif mutation == 'log': watcher['argv'][watcher['argv'].index('--log')+1] = '/tmp/other.log'
            else: watcher['argv'][2] = '/tmp/g4_train_watch.py'
            with self.assertRaises(w.Refuse): identity(fixture)

    def test_child_parent_and_exact_argv_refused(self):
        for mutation in ('parent', 'argv'):
            fixture = process_fixture()
            if mutation == 'parent': fixture[2]['ppid'] = 9
            else: fixture[2]['argv'] = [*fixture[2]['argv'], '--other']
            with self.assertRaises(w.Refuse): identity(fixture)

    def test_smoke_refused_even_with_matching_argv(self):
        fixture = process_fixture()
        fixture[2]['argv'].extend(['--smoke-steps', '60'])
        fixture[1]['argv'] = fixture[1]['argv'][:fixture[1]['argv'].index('--')+1]+fixture[2]['argv']
        with self.assertRaises(w.Refuse): identity(fixture)

    def test_pinned_identity_reuse_refused(self):
        fixture = process_fixture(); pinned = identity(fixture)
        fixture[2]['start_ticks'] += 1; fixture[-1]['pinned'] = pinned
        with self.assertRaises(w.Refuse): identity(fixture)

    def test_two_verifications_before_pidfd_signal(self):
        pinned = identity(process_fixture()); events = []
        with mock.patch.object(w, 'current_identity', side_effect=lambda *a: events.append('verify') or pinned), \
             mock.patch.object(w.os, 'pidfd_open', side_effect=lambda pid: events.append(('open', pid)) or 77), \
             mock.patch.object(w.signal, 'pidfd_send_signal', side_effect=lambda *a: events.append(('signal', *a))), \
             mock.patch.object(w.os, 'close', side_effect=lambda fd: events.append(('close', fd))):
            w.send_health_stop(ARM, argparse.Namespace(), pinned)
        self.assertEqual(events, ['verify', ('open', 40002), 'verify', ('signal', 77, w.signal.SIGTERM), ('close', 77)])

    def test_identity_race_never_signals_and_closes_fd(self):
        pinned = identity(process_fixture())
        with mock.patch.object(w, 'current_identity', side_effect=[pinned, w.Refuse('changed')]), \
             mock.patch.object(w.os, 'pidfd_open', return_value=77), mock.patch.object(w.os, 'close') as close, \
             mock.patch.object(w.signal, 'pidfd_send_signal') as send:
            with self.assertRaises(w.Refuse): w.send_health_stop(ARM, argparse.Namespace(), pinned)
        send.assert_not_called(); close.assert_called_once_with(77)


class ObserverBehavior(unittest.TestCase):
    def fixture(self, temp, enforce=False):
        args = w.parse_args(['--state-dir', str(Path(temp)/'state'), '--no-progress', '--queue-pid', '40001',
                             '--queue-start-ticks', '10001', '--queue-script', str(w.QUEUE_SCRIPTS[1])])
        args.logs_dir = Path(temp)/'logs'; args.logs_dir.mkdir()
        args.enforce_user_health = enforce
        observer = w.Observer(args)
        self.addCleanup(observer.lock.close)
        return observer

    def test_default_read_only_and_cli_enforcement_pins(self):
        self.assertFalse(w.parse_args([]).enforce_user_health)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (['--enforce-user-health'], ['--queue-pid', '1'], ['--queue-script', '/tmp/queue.sh'],
                         ['--enforce-user-health', '--queue-pid', '1', '--queue-start-ticks', '2', '--ctrl', '/tmp/ref']):
                with self.assertRaises(SystemExit): w.parse_args(argv)

    def test_read_only_does_not_signal_health_violation(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp)
            (observer.args.logs_dir/f'train_g4_{ARM}.log').write_text('Step 100: pc_e_true=1\nStep 300: fm_loss=2\n')
            with mock.patch.object(w, 'current_identity', side_effect=w.Refuse('fixture')), mock.patch.object(w, 'send_health_stop') as send:
                result = observer.tick_arm(ARM, {}, {'ctrl': {300: data()}, 'v2': {}})
            send.assert_not_called(); self.assertEqual(result['health'][0]['outcome'], 'READ_ONLY')

    def test_red_milestone_does_not_signal(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            (observer.args.logs_dir/f'train_g4_{ARM}.log').write_text('Step 100: pc_e_true=1\nStep 1000: fm_loss=1.4, pc_e_true=1, pc_logratio=0.1\n')
            with mock.patch.object(w, 'current_identity', return_value=identity(process_fixture())), mock.patch.object(w, 'send_health_stop') as send:
                result = observer.tick_arm(ARM, {}, {'ctrl': {1000: data()}, 'v2': {}})
            self.assertEqual(result['milestones']['1000'], 'RED'); send.assert_not_called()

    def test_source_conflict_never_green_or_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            path = observer.args.logs_dir/f'train_g4_{ARM}.log'
            path.write_text('Step 100: pc_e_true=1\nStep 1000: fm_loss=1, pc_e_true=1, pc_logratio=0.5\n')
            path.with_suffix('.health.jsonl').write_text(json.dumps(dict(step=1000, metrics=data(fm=2), child_pid=40003))+'\n')
            with mock.patch.object(w, 'current_identity', return_value=identity(process_fixture())), mock.patch.object(w, 'send_health_stop') as send:
                result = observer.tick_arm(ARM, {}, {'ctrl': {1000: data()}, 'v2': {}})
            self.assertEqual(result['milestones']['1000'], 'WAITING')
            self.assertEqual(result['health'], [])
            send.assert_not_called()

    def test_middle_bad_health_line_does_not_disable_good_fm(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            path = observer.args.logs_dir/f'train_g4_{ARM}.log'
            path.write_text('Step 100: pc_e_true=1\nStep 400: fm_loss=2\n')
            path.with_suffix('.health.jsonl').write_text('{broken}\n'+json.dumps(dict(step=400, metrics={'fm_loss':2}, child_pid=40003))+'\n')
            with mock.patch.object(w, 'current_identity', return_value=identity(process_fixture())), mock.patch.object(w, 'send_health_stop') as send:
                result = observer.tick_arm(ARM, {}, {'ctrl': {400: data()}, 'v2': {}})
            send.assert_called_once()
            self.assertEqual(result['health'][0]['step'], 400)

    def test_baseline_conflict_blocks_e_true_not_good_fm(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp)/'train.log'
            log.write_text('Step 100: pc_e_true=1\nStep 400: fm_loss=2, pc_e_true=100\n')
            log.with_suffix('.health.jsonl').write_text(json.dumps(dict(step=100, metrics={'pc_e_true':2}, child_pid=40003))+'\n')
            merged, issues, sources = w.training_records(log)
            self.assertTrue(issues); self.assertEqual(sources['quarantined_steps'], [100])
            self.assertNotIn(100, merged)
            self.assertEqual([r['kind'] for r in w.health_violations(merged, {400:data()})], ['fm_above_reference_1_5'])
            self.assertEqual(w.milestone(ARM, {**merged,1000:data()}, {1000:data()}, 1000)['status'], 'WAITING')

    def test_conflict300_quarantined_but_good400_can_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp)/'train.log'
            log.write_text('Step 100: pc_e_true=1\nStep 300: fm_loss=2\nStep 400: fm_loss=2\n')
            log.with_suffix('.health.jsonl').write_text(json.dumps(dict(step=300, metrics={'fm_loss':3}, child_pid=40003))+'\n')
            merged, issues, sources = w.training_records(log)
            self.assertEqual(sources['quarantined_steps'], [300])
            self.assertEqual([r['step'] for r in w.health_violations(merged, {300:data(),400:data()})], [400])

    def test_each_arm_has_independent_identity_and_stop_state(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            arms = [ARM, 'v2pcc_ns03_s42']
            for arm in arms:
                (observer.args.logs_dir/f'train_g4_{arm}.log').write_text('Step 100: pc_e_true=1\nStep 300: fm_loss=2\n')
            def current(arm, *args): return identity(process_fixture(arm=arm))
            with mock.patch.object(w, 'current_identity', side_effect=current), mock.patch.object(w, 'send_health_stop') as send:
                for arm in arms: observer.tick_arm(arm, {}, {'ctrl': {300: data()}, 'v2': {300: data()}})
                for arm in arms: observer.tick_arm(arm, {}, {'ctrl': {300: data()}, 'v2': {300: data()}})
            self.assertEqual(send.call_count, 2)
            self.assertEqual(len(observer.state['runs']), 2)
            self.assertTrue(all('stop_sent' in state for state in observer.state['runs'].values()))
            observer.args.queue_pid = 50001
            with mock.patch.object(w, 'current_identity', side_effect=w.Refuse('new queue')), mock.patch.object(w, 'send_health_stop') as send:
                observer.tick_arm(ARM, {}, {'ctrl': {300: data()}, 'v2': {}})
            self.assertEqual(len(observer.state['runs']), 3)
            send.assert_not_called()

    def test_readonly_never_advertises_enforcement_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp)
            observer.readiness()
            self.assertFalse((observer.args.state_dir/'ready.json').exists())

    def test_ready_binds_actual_queue_and_refreshes_heartbeat(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            queue = process_fixture()[0]
            own = dict(pid=os.getpid(), start_ticks=9988, state='S', uid=os.getuid())
            with mock.patch.object(w, 'proc', side_effect=lambda pid: own if pid == os.getpid() else queue):
                observer.readiness()
                first = w.load(observer.args.state_dir/'ready.json')
                self.assertEqual(first['status'], 'READY')
                self.assertEqual(first['queue_pid'], 40001)
                self.assertEqual(first['queue_start_ticks'], 10001)
                self.assertEqual(first['queue_script'], str(w.QUEUE_SCRIPTS[1]))
                self.assertEqual(first['source_sha256'], w.SOURCE_SHA256)
                self.assertTrue(first['enforce_user_health'])
                observer.readiness()
                self.assertGreaterEqual(w.load(observer.args.state_dir/'ready.json')['heartbeat_utc'], first['heartbeat_utc'])

    def test_invalid_queue_replaces_ready_with_not_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            w.atomic(observer.args.state_dir/'ready.json', {'status': 'READY'})
            with mock.patch.object(w, 'proc', return_value=None): observer.readiness()
            self.assertEqual(w.load(observer.args.state_dir/'ready.json')['status'], 'NOT_READY')

    def test_changed_loaded_source_cannot_advertise_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            observer = self.fixture(temp, enforce=True)
            with mock.patch.object(w, 'proc', return_value=process_fixture()[0]), mock.patch.object(w, 'SOURCE_SHA256', '0'*64):
                observer.readiness()
            self.assertEqual(w.load(observer.args.state_dir/'ready.json')['status'], 'NOT_READY')


if __name__ == '__main__':
    unittest.main(verbosity=2)
