"""E5 CPU contract/integration checks. Run with JAX_PLATFORMS=cpu and the JAX Python."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

os.environ['JAX_PLATFORMS'] = 'cpu'
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN/'eval'))
import numpy as np
import eae_launch
import eae_run
import eae_serve
import step_artifacts
import step_bon_report as report
import step_eval
import step_oracle

VALIDATION = RUN/'implementation/e5_20261022/validation'
VALIDATION.mkdir(parents=True, exist_ok=True)


class Contracts(unittest.TestCase):
    def test_noise_zero_and_prefix(self):
        for call in (0, 3):
            n16 = step_eval.candidate_noise(100123, 7, 2, call, 16)
            np.testing.assert_array_equal(n16[0], step_eval.step_noise(100123, 7, 2, call))
            np.testing.assert_array_equal(n16[:8], step_eval.candidate_noise(100123, 7, 2, call, 8))
            self.assertFalse(np.array_equal(n16[0], n16[1]))
        with self.assertRaises(ValueError): step_eval.candidate_noise(0, 0, 0, 0, 0)

    def test_score_absolute_transform_and_sigmoid(self):
        adapter = object.__new__(eae_serve.EaeAdapter)
        adapter.model = types.SimpleNamespace(ck_queries=4)
        adapter._observation = lambda *_: ({}, 'observation')
        seen = []
        def transform(raw):
            seen.append(raw['prompt'])
            # Match the real DeltaActions transform's in-place operation.
            raw['actions'] -= raw['state']
            return dict(actions=np.pad(raw['actions'], ((0, 0), (0, 18))))
        adapter.policy = types.SimpleNamespace(_input_transform=transform)
        def score(observation, acts):
            self.assertEqual(observation, 'observation')
            self.assertEqual(acts.shape, (1, 2, 50, 32))
            np.testing.assert_array_equal(np.asarray(acts)[0, :, :, :14], 2.)
            return np.array([[[4., 0., -2.], [-3., 2., 0.]]])
        adapter.score_chunks = score
        original = np.full((2, 50, 14), 3., dtype=np.float32)
        wire_actions = np.frombuffer(original.tobytes(), dtype=np.float32).reshape(original.shape)
        self.assertFalse(wire_actions.flags.writeable)
        answer = adapter.predict_action([np.zeros((4, 4, 3), np.uint8)]*3, np.ones(14), 'other instruction',
                                        actions=wire_actions, op='score')
        np.testing.assert_array_equal(wire_actions, original)
        np.testing.assert_allclose(answer['check'], [[4, .5, 1/(1+np.exp(2))], [-3, 1/(1+np.exp(-2)), .5]], atol=1e-6)
        self.assertEqual(seen, ['other instruction']*2)
        adapter.predict_action([np.zeros((4, 4, 3), np.uint8)]*3, np.ones(14), 'writable input',
                               actions=original, op='score')
        np.testing.assert_array_equal(original, 3.)
        for invalid in (np.zeros((50, 14)), np.zeros((0, 50, 14)), np.full((1, 50, 14), np.nan)):
            with self.assertRaises(ValueError):
                adapter.predict_action([], np.ones(14), 'bad', actions=invalid, op='score')

    def test_sample_uses_true_caption_and_checks_hash(self):
        calls = []
        noise = step_eval.candidate_noise(1, 2, 3, 4, 2)
        def request(payload):
            calls.append(payload)
            if payload['op'] == 'check':
                return dict(ok=True, data=dict(actions=np.ones((2, 50, 14)), check=np.zeros((2, 3)),
                                              noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest()))
            return dict(ok=True, data=dict(check=np.ones((2, 3))))
        chunks, check, true = step_eval.sample_candidates(types.SimpleNamespace(predict_action=request), [], [], 'cf', 'true', noise)
        self.assertEqual([c['lang'] for c in calls], ['cf', 'true'])
        np.testing.assert_array_equal(calls[1]['actions'], chunks)
        self.assertEqual(eae_run.select('first', chunks, check, [1]), 0)
        self.assertEqual(eae_run.select('score', chunks, np.array([[0, 0, 0], [2, 0, 0]]), [1]), 1)

    def test_historical_score_layout_keeps_all_candidates(self):
        adapter = object.__new__(eae_serve.EaeAdapter)
        adapter.model = types.SimpleNamespace(ck_queries=4)
        adapter._observation = lambda *_: ({}, dict(state=np.zeros((1, 32))))
        adapter.policy = types.SimpleNamespace(_input_transform=lambda raw: dict(
            actions=np.pad(raw['actions'], ((0, 0), (0, 18)))))
        batches = []
        def score(obs, acts):
            self.assertEqual(obs['state'].shape, (5, 32))
            self.assertEqual(acts.shape, (5, 5, 50, 32))
            batches.append(np.asarray(acts))
            return np.stack([acts[:, :, 0, 0], np.zeros((5, 5)), np.zeros((5, 5))], axis=-1)
        adapter.score_chunks = score
        targets = np.broadcast_to(np.arange(7, dtype=np.float32)[:, None, None], (7, 50, 14))
        result = adapter.predict_action([np.zeros((4, 4, 3), np.uint8)]*3, np.zeros(14), 'caption',
                                        actions=targets, op='score', score_layout='heldout')
        np.testing.assert_array_equal(result['check'][:, 0], np.arange(7))
        self.assertEqual(len(batches), 2)
        self.assertEqual(result['score_layout'], 'heldout')

    def test_scene_auc_ties_and_degenerate(self):
        self.assertEqual(report.auc([0, 1], [0, 1]), 1.)
        self.assertEqual(report.auc([0, 1], [1, 0]), 0.)
        self.assertEqual(report.auc([0, 1], [1, 1]), .5)
        self.assertIsNone(report.auc([1, 1], [0, 1]))
        self.assertAlmostEqual(report.auc([0, 0, 1], [0, 2, 1], [3, 1, 2]), .75)
        rs = [dict(scene='a', follow=False, score=0), dict(scene='b', follow=True, score=1)]
        self.assertEqual(report.auc_stat(rs, 'score', 100)['value'], 1.)
        self.assertIsNone(report.mean_stat([], 'follow', 10)['value'])

    def test_pairing_rejects_changed_plan_or_caption(self):
        base = dict(scene='t/0', key=('t/0', 0, 'arm'), condition='arm', instruction='cf', frames=[],
                    instruction_frames=[], expert_sha256='a', follow=False, success=True)
        result = report.paired_comparison([base], [dict(base, follow=True)], 10)
        self.assertEqual(result['metrics']['arm/follow']['wins'], 1)
        result = report.paired_comparison([base], [dict(base, expert_sha256='b')], 10)
        self.assertEqual(result['excluded']['different_or_missing_expert'], 1)
        result = report.paired_comparison([base], [dict(base, instruction='changed')], 10)
        self.assertEqual(result['excluded']['different_instruction'], 1)

    def test_calibration_completion_and_censoring(self):
        row = dict(scene='a', condition='step', success_at=40, actions=40,
                   call_start=[0, 25], check=[[0, 0, .1], [0, .625, .9]])
        data = report.calibration([row], 10)
        self.assertEqual(data['progress_mae']['value'], 0.)
        self.assertEqual(data['done_accuracy']['value'], 1.)
        censored = report.calibration([dict(row, success_at=None, actions=30)], 10)
        self.assertEqual(censored['done_censored'], 1)
        self.assertEqual(censored['progress_censored'], 2)

    def test_expert_copy_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=VALIDATION) as tmp:
            src, dst = Path(tmp)/'source', Path(tmp)/'destination'
            for root in (src, dst):
                (root/'task/episode000').mkdir(parents=True)
                (root/'spec.json').write_text(json.dumps(dict(tasks=['task'], episodes=[0, 1])))
            (src/'task/episode000/expert.pkl').write_bytes(b'plan')
            self.assertEqual(step_artifacts.copy_experts(src, dst, ['task'], [0, 1])['paired'], 1)
            (dst/'task/episode000/expert.pkl').write_bytes(b'new plan')
            with self.assertRaises(ValueError): step_artifacts.copy_experts(src, dst, ['task'], [0])

    def test_old_launch_spec_unchanged_and_new_worker(self):
        with tempfile.TemporaryDirectory(dir=VALIDATION) as tmp:
            root = Path(tmp)
            argv = ['eae_launch', '--name', 'old', '--checkpoint', str(root/'ck'), '--variant', 'base',
                    '--arm', 'step', '--tasks', 'task', '--episodes', '0']
            with mock.patch.object(eae_launch, 'HERE', root), mock.patch.object(eae_launch, 'summarize', return_value={'complete': True}), \
                 mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                eae_launch.main()
            spec = json.loads((root/'results/old/spec.json').read_text())
            self.assertEqual(set(spec), {'name', 'checkpoint', 'variant', 'arm', 'execute', 'rate', 'video', 'tasks',
                                        'episodes', 'thresholds', 'out', 'mlp', 'worker'})
            self.assertEqual(spec['worker'], 'step_eval.py')
            argv[2] = 'new'
            argv += ['--worker', 'step_oracle.py', '--candidates', '16', '--select', 'score', '--max-steps', '3']
            with mock.patch.object(eae_launch, 'HERE', root), mock.patch.object(eae_launch, 'summarize', return_value={'complete': True}), \
                 mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                eae_launch.main()
            spec = json.loads((root/'results/new/spec.json').read_text())
            self.assertEqual((spec['worker'], spec['candidates']), ('step_oracle.py', 16))

    def test_oracle_reset_fixed_horizon_resume_and_curves(self):
        scene = dict(seed=1, episode=0)
        frames = [dict(arm='left', verb='move')]
        instructed = [dict(arm='right', verb='move')]
        step = dict(caption='left', frames=frames)
        created = []
        class Env:
            def __init__(self): self.take_action_cnt, self.step_lim, self.eval_success = 0, 10, False
            def take_action(self, action, action_type):
                # Test would fail at action 2 without clearing the normal success latch.
                assert not self.eval_success and self.take_action_cnt < self.step_lim
                self.take_action_cnt += 1; self.eval_success = True
        def replay(*_):
            env = Env(); created.append(env); return env
        def snapshot(env, objects):
            return dict(left_ee=[0, 0, 0], right_ee=[env.take_action_cnt*.01, 0, 0], left_closed=False, right_closed=False), {}
        with tempfile.TemporaryDirectory(dir=VALIDATION) as tmp:
            out = Path(tmp)/'task/episode000'; out.mkdir(parents=True)
            step_artifacts.save_npz(out/'step0_arm_candidates.npz', cands=np.zeros((16, 50, 14)),
                                    check=np.zeros((16, 3)), check_true=np.zeros((16, 3)), start_ee=np.zeros((2, 3)), start_objects=np.array([]))
            args = (out, scene, step, 0, [step], 'arm', 'right', instructed, [], {}, [{}], None,
                    types.SimpleNamespace(safe_close_env=lambda *_args, **_kw: None), {}, {}, None, 16)
            with mock.patch.object(step_oracle, 'replay_start', side_effect=replay), \
                 mock.patch.object(step_oracle, 'snapshot', side_effect=snapshot), \
                 mock.patch.object(step_oracle, 'step_success', return_value=False):
                result = step_oracle.run_condition(*args)
                self.assertEqual(len(created), 16)
                self.assertTrue(all(c['follow'] and c['actions'] == 50 for c in result['candidates']))
                step_oracle.run_condition(*args)
                self.assertEqual(len(created), 16)  # completed condition is never rerun
                # Simulate interruption after two candidates: only the remaining fourteen execute.
                (out/'step0_arm.json').unlink()
                result['candidates'] = result['candidates'][:2]; result['complete'] = False
                (out/'step0_arm.partial.json').write_text(json.dumps(result))
                step_oracle.run_condition(*args)
                self.assertEqual(len(created), 30)
            data = report.oracle_report(Path(tmp), 10)['arm']
            self.assertEqual(data['oracle@16']['value'], 1.)
            self.assertEqual(data['ranking_single_class_excluded'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
