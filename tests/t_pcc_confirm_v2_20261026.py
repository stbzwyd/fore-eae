"""CPU-only regression tests for the preregistered PCC v2 checker.

Temporary fixtures are confined to this validation directory and are removed;
they never populate eval/results or masquerade as measured experiments.
"""
import copy
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

RUN = Path(__file__).resolve().parents[1]
SOURCE = RUN / 'eval' / 'pcc_confirm_v2_20261026.py'
spec = importlib.util.spec_from_file_location('pcc_confirm_v2_20261026', SOURCE)
pcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcc)


def record(value=False, trivial=False):
    return dict(row=dict(instruction='raise the bell with the right arm',
                         frames=[dict(verb='press', arm='right', obj='bell')],
                         instruction_frames=[dict(verb='raise', arm='right', obj='bell')]),
                motion_follow=value, trivial=trivial)


def arms_fixture():
    base = {('task_a', 0, 0, 'motion'): record(),
            ('task_a', 1, 0, 'motion'): record(True),
            ('task_b', 0, 0, 'motion'): record(None),
            ('task_b', 1, 0, 'motion'): record(False, trivial=True)}
    return {role: copy.deepcopy(base) for role in pcc.RUNS}


class GateTests(unittest.TestCase):
    def test_positive_exact_mei_inclusive(self):
        self.assertEqual(pcc.gate(Fraction(1, 20), Fraction(1, 20), [0.001, 0.1]), 'POSITIVE')

    def test_zero_lower_is_not_positive(self):
        self.assertEqual(pcc.gate(Fraction(1, 20), Fraction(1, 20), [0.0, 0.1]), 'INCONCLUSIVE')
        self.assertEqual(pcc.gate(.1, .1, [-1e-15, .2]), 'INCONCLUSIVE')

    def test_mei_upper_is_not_negative(self):
        self.assertEqual(pcc.gate(0, .04, [-.01, .05]), 'INCONCLUSIVE')
        self.assertEqual(pcc.gate(0, .04, [-.01, np.nextafter(.05, 0)]), 'NEGATIVE')

    def test_each_seed_is_required(self):
        self.assertEqual(pcc.gate(Fraction(49, 1000), Fraction(1, 5), [.01, .3]), 'INCONCLUSIVE')
        self.assertEqual(pcc.gate(Fraction(1, 5), Fraction(49, 1000), [.01, .3]), 'INCONCLUSIVE')

    def test_invalid_ci(self):
        for ci in ([.2, .1], [float('nan'), .1]):
            with self.assertRaises(pcc.ProtocolReview):
                pcc.gate(.1, .1, ci)


class SpecTests(unittest.TestCase):
    def test_exact_official_evaluation_and_checkpoint_binding(self):
        for role, name in pcc.RUNS.items():
            spec = dict(name=name, worker='step_eval.py', arm='step', execute=25, variant='check',
                        tasks=list(pcc.DEV8), episodes=list(range(20)),
                        checkpoint=f'/read_only_mirror/{pcc.EXPERIMENTS[role]}/5000')
            self.assertEqual(pcc.validate_spec(spec, role)['experiment'], pcc.EXPERIMENTS[role])
            for field, value in (('execute', 50), ('replicate', 1), ('worker', 'step_oracle.py'),
                                 ('scene_panel', '/custom'), ('conditions', ['motion']),
                                 ('checkpoint', '/wrong_experiment/5000'),
                                 ('episodes', list(range(20, 40)))):
                changed = dict(spec, **{field: value})
                with self.subTest(role=role, field=field), self.assertRaises(pcc.ProtocolReview):
                    pcc.validate_spec(changed, role)


class BootstrapTests(unittest.TestCase):
    def test_opposite_step_effects_within_scene_always_cancel(self):
        keys = [('a', episode, step, 'motion') for episode in range(4) for step in range(2)]
        values = [[0, 1, 0, 1], [1, 0, 1, 0]] * 4
        result = pcc.cluster_statistics(keys, values)
        self.assertEqual(result['pooled_ci95'], [0, 0])
        self.assertEqual(result['seed_ci95'], {'42': [0, 0], '43': [0, 0]})

    def test_scene_cluster_keeps_steps_paired_and_row_weighted(self):
        keys = [('a', 0, 0, 'motion'), ('a', 0, 1, 'motion'), ('a', 1, 0, 'motion')]
        values = [[0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 0]]
        result = pcc.cluster_statistics(keys, values, samples=10000)
        self.assertEqual(result['n_scenes'], 2)
        self.assertEqual(result['exact_delta_s42'], '2/3')
        self.assertEqual(result['pooled_ci95'], [0, 1])
        # Reproduce the analytical cluster-bootstrap distribution independently.
        rng = np.random.default_rng(0)
        draws = rng.integers(2, size=(10000, 2))
        successes = np.asarray([2, 0])[draws].sum(axis=1)
        counts = np.asarray([2, 1])[draws].sum(axis=1)
        self.assertEqual(result['pooled_ci95'], np.quantile(successes / counts, [.025, .975]).tolist())

    def test_task_strata_prevent_task_mix_variation(self):
        keys = [('a', 0, 0, 'motion'), ('b', 0, 0, 'motion'), ('b', 1, 0, 'motion')]
        result = pcc.cluster_statistics(keys, [[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(result['bootstrap']['samples'], 10000)
        self.assertEqual(result['bootstrap']['strata'], {'a': {'scenes': 1, 'rows': 1}, 'b': {'scenes': 2, 'rows': 2}})
        self.assertEqual(result['pooled_ci95'], [1 / 3, 1 / 3])

    def test_both_seeds_share_draws_and_deltas_are_equally_averaged(self):
        keys = [('a', i, 0, 'motion') for i in range(4)]
        # Seed42 improves exactly where seed43 declines: all paired pooled draws cancel.
        values = [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]]
        result = pcc.cluster_statistics(keys, values)
        self.assertEqual(result['delta_s42'], .25)
        self.assertEqual(result['delta_s43'], -.25)
        self.assertEqual(result['pooled_delta'], 0)
        self.assertEqual(result['pooled_ci95'], [0, 0])
        self.assertTrue(result['bootstrap']['same_draws_across_seeds'])

    def test_equal_seed_averaging_and_exact_mei(self):
        keys = [('a', i, 0, 'motion') for i in range(20)]
        values = [[0, int(i == 0), 0, int(i < 3)] for i in range(20)]
        result = pcc.cluster_statistics(keys, values)
        self.assertEqual(result['exact_delta_s42'], '1/20')
        self.assertEqual(result['exact_delta_s43'], '3/20')
        self.assertEqual(result['pooled_delta'], .1)

    def test_pooled_mei_boundary_survives_opposite_seed_roundoff(self):
        keys = [('a', 0, step, 'motion') for step in range(20)]
        values = [[0, int(i < 3), int(i == 0), 0] for i in range(20)]
        result = pcc.cluster_statistics(keys, values)
        self.assertEqual(result['pooled_ci95'], [.05, .05])
        self.assertEqual(result['pooled_delta'], .05)
        self.assertEqual(result['status'], 'INCONCLUSIVE')

    def test_duplicating_every_row_preserves_estimate_ci_and_draws(self):
        keys = [('a', i // 2, i % 2, 'motion') for i in range(6)] + [('b', 0, 0, 'motion')]
        values = [[0, 1, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 1],
                  [0, 1, 0, 1], [1, 1, 1, 0], [0, 0, 0, 1]]
        a = pcc.cluster_statistics(keys, values)
        b = pcc.cluster_statistics(keys + keys, values + values)
        for field in ('means', 'delta_s42', 'delta_s43', 'pooled_delta', 'pooled_ci95', 'seed_ci95', 'status'):
            self.assertEqual(a[field], b[field], field)
        self.assertEqual(a['bootstrap']['draw_sha256'], b['bootstrap']['draw_sha256'])

    def test_no_empty_nonbinary_or_unpaired_data(self):
        for keys, values in (([], []), ([('a', 0)], [[0, 1, 0]]),
                             ([('a', 0)], [[0, 2, 0, 1]]),
                             ([('a', 0)], [[0, float('nan'), 0, 1]])):
            with self.assertRaises(pcc.ProtocolReview):
                pcc.cluster_statistics(keys, values)


class EligibilityTests(unittest.TestCase):
    def test_frozen_keyset_and_default_unknown_trivial_exclusions(self):
        keys, audit = pcc.validate_panel(arms_fixture(), expected_rows=2)
        self.assertEqual(len(keys), 2)
        self.assertEqual(audit['motion_unknown'], 1)
        self.assertEqual(audit['excluded_trivial'], 1)
        self.assertEqual(audit['frozen_key_sha256'], pcc.key_sha(keys))

    def test_never_silently_intersect_or_drop_candidate_rows(self):
        for change in ('key', 'caption', 'frames', 'trivial', 'unknown', 'new_known'):
            arms = arms_fixture()
            candidate = arms['candidate_s43']
            key = ('task_a', 0, 0, 'motion')
            if change == 'key':
                del candidate[key]
            elif change == 'caption':
                candidate[key]['row']['instruction'] = 'different caption'
            elif change == 'frames':
                candidate[key]['row']['frames'][0]['verb'] = 'hover'
            elif change == 'trivial':
                candidate[key]['trivial'] = True
            elif change == 'unknown':
                candidate[key]['motion_follow'] = None
            else:
                candidate[('task_b', 0, 0, 'motion')]['motion_follow'] = True
            with self.subTest(change=change), self.assertRaises(pcc.ProtocolReview):
                pcc.validate_panel(arms, expected_rows=2)

    def test_baseline_seed_eligibility_must_match(self):
        arms = arms_fixture()
        arms['baseline_s43'][('task_a', 0, 0, 'motion')]['trivial'] = True
        with self.assertRaises(pcc.ProtocolReview):
            pcc.validate_panel(arms, expected_rows=2)

    def test_empty_unknown_and_wrong_panel_size(self):
        with self.assertRaises(pcc.ProtocolReview):
            pcc.validate_panel({role: {} for role in pcc.RUNS})
        arms = arms_fixture()
        with self.assertRaises(pcc.ProtocolReview):
            pcc.validate_panel(arms)  # production expectation is fixed at 290
        for arm in arms.values():
            for rec in arm.values():
                rec['motion_follow'] = None
        with self.assertRaises(pcc.ProtocolReview):
            pcc.validate_panel(arms, expected_rows=0)


class MissingDataTests(unittest.TestCase):
    def setUp(self):
        pcc.OUTPUT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='test_fixture_', dir=pcc.OUTPUT)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_inputs_never_import_heavy_helpers_or_emit_outcomes(self):
        with mock.patch.object(pcc, 'load_and_assess', side_effect=AssertionError('must not load')), \
             mock.patch.object(pcc, 'source_provenance', return_value={'manifest_sha256': 'fixture'}):
            report = pcc.assess(self.root)
        self.assertEqual(report['status'], 'WAITING_DATA')
        self.assertNotIn('statistics', report)
        self.assertTrue(all(v['result_scenes'] == 0 for v in report['inputs'].values()))

    def test_default_and_frozen_preregistration_sources_match_and_fail_cleanly(self):
        default = pcc.source_provenance([])
        frozen = self.root / 'preregistration.md'
        frozen.write_text(default['preregistration_section'])
        explicit = pcc.source_provenance([], frozen)
        self.assertEqual(explicit['preregistration_section_sha256'], pcc.SECTION_SHA256)
        frozen.write_text(default['preregistration_section'] + '\nmodified')
        with self.assertRaises(pcc.ProtocolReview):
            pcc.source_provenance([], frozen)
        frozen.write_text('old log without preregistration')
        with self.assertRaises(pcc.ProtocolReview):
            pcc.source_provenance([], frozen)
        with self.assertRaises(pcc.ProtocolReview):
            pcc.source_provenance([], self.root/'missing.md')

    def test_provenance_change_invalidates_computed_statistics(self):
        manifests = [{'manifest_sha256': 'before'}, {'manifest_sha256': 'after'}]
        with mock.patch.object(pcc, 'preflight', return_value=({}, [], [])), \
             mock.patch.object(pcc, 'source_provenance', side_effect=manifests), \
             mock.patch.object(pcc, 'load_and_assess', return_value={'statistics': {'status': 'POSITIVE'}}):
            report = pcc.assess(self.root)
        self.assertEqual(report['status'], 'WAIT_PROTOCOL_REVIEW')
        self.assertNotIn('statistics', report)
        self.assertFalse(report['provenance']['stable_during_check'])

    def test_incomplete_loaded_traces_wait_and_denominator_mismatch_requires_review(self):
        for error, expected in ((pcc.WaitingData('empty saved trace'), 'WAITING_DATA'),
                                (pcc.ProtocolReview('frozen eligibility mismatch'), 'WAIT_PROTOCOL_REVIEW')):
            with self.subTest(expected=expected), \
                 mock.patch.object(pcc, 'preflight', return_value=({}, [], [])), \
                 mock.patch.object(pcc, 'source_provenance', return_value={'manifest_sha256': 'fixed'}), \
                 mock.patch.object(pcc, 'load_and_assess', side_effect=error):
                report = pcc.assess(self.root)
            self.assertEqual(report['status'], expected)
            self.assertNotIn('statistics', report)

    def test_incomplete_scene_outputs_wait(self):
        path = self.root / pcc.RUNS['candidate_s42'] / pcc.DEV8[0] / 'episode000' / 'result.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(task=pcc.DEV8[0], episode=0, rollouts=[])))
        inventory, problems, _ = pcc.preflight(self.root)
        self.assertEqual(inventory['candidate_s42']['result_scenes'], 1)
        self.assertTrue(inventory['candidate_s42']['errors'])
        self.assertTrue(problems)

    def test_all_160_scene_jsons_with_missing_trace_still_wait(self):
        for task, episode in pcc.SCENES:
            path = self.root / pcc.RUNS['candidate_s42'] / task / f'episode{episode:03d}' / 'result.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(task=task, episode=episode,
                                           rollouts=[dict(step=0, condition='motion')])))
        inventory, problems, _ = pcc.preflight(self.root)
        self.assertEqual(inventory['candidate_s42']['result_scenes'], 160)
        self.assertEqual(len(inventory['candidate_s42']['errors']), 160)
        self.assertTrue(problems)

    def test_plan_cli_uses_stdlib_only(self):
        # -S excludes site-packages, so NumPy/JAX cannot be imported accidentally.
        result = subprocess.run([sys.executable, '-S', str(SOURCE), '--plan',
                                 '--results-root', str(self.root)], check=True,
                                capture_output=True, text=True,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
                                         PYTHONDONTWRITEBYTECODE='1'))
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'WAITING_DATA')
        self.assertNotIn('statistics', report)

    def test_exclusive_timestamp_outputs_preserve_prior_bytes(self):
        report = dict(status='WAITING_DATA', reasons=['test fixture'])
        first = pcc.save_report(report, self.root)
        old = (first / 'report.json').read_bytes()
        second = pcc.save_report(report, self.root)
        self.assertNotEqual(first, second)
        self.assertEqual((first / 'report.json').read_bytes(), old)


if __name__ == '__main__':
    unittest.main(verbosity=2)
