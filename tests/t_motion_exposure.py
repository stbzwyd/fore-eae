import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('exposure',ROOT/'training/audit_motion_exposure.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def test_original_cf_prefix_has_three_copies_then_two(self):
        a=m.index_exposure(0,35352,73955);b=m.index_exposure(35352,73955,73955)
        self.assertEqual(a['indices'],35352*3);self.assertEqual(b['indices'],38603*2)
        self.assertEqual(a['indices']+b['indices'],183262)
    def test_crossing_prefix_boundary_counts_exact_partial_overlap(self):
        x=m.index_exposure(35350,35355,73955);self.assertEqual(x['indices'],5*2+2)
    def test_appended_motion_has_realized_exposure_distinct_from_uniform_formula(self):
        x=m.index_exposure(73955,78955,78955)
        self.assertEqual(x['indices'],10000)
        self.assertLess(x['probability'],x['nominal_uniform_probability'])
    def test_new_and_original_true_frames_are_not_conflated(self):
        self.assertEqual(m.category(dict(kind='true')),'original_true')
        self.assertEqual(m.category(dict(pair_id='p',variant='motion_true',kind='true')),'new_grasp')
        self.assertEqual(m.category(dict(pair_id='p',variant='motion_alternative',kind='motion')),'new_push')


if __name__=='__main__':unittest.main(verbosity=2)
