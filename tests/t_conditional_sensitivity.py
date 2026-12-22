"""Small CPU-only numerical/selection contracts, no VLA or GPU execution."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'training/loss_variants'))
import conditional_sensitivity as diagnostic


class Tests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((3,32));self.b=self.a.copy();self.b[:,0]=.5
        self.x=np.random.default_rng(4).normal(size=self.a.shape)
        self.valid=np.array([True,True,False]);self.t=.9

    def metrics(self,va,vb,**kwargs):
        values=dict(va=va,vb=vb,xa=self.x,xb=self.x,aa=self.a,ab=self.b,
                    valid_horizon=self.valid,time=self.t,panel='common_input')
        values.update(kwargs)
        return diagnostic.condition_metrics(**values)

    def correct(self):return (self.x-self.a)/self.t,(self.x-self.b)/self.t

    def test_correct_targets_have_zero_endpoint_error_and_matching_direction(self):
        row=self.metrics(*self.correct())
        self.assertAlmostEqual(row['endpoint_correct_mse'],0.,places=25)
        self.assertTrue(row['assignment_correct'])
        self.assertAlmostEqual(row['delta_endpoint_direction_cosine'],1.)
        self.assertAlmostEqual(row['delta_velocity_correct_target_direction_cosine'],1.)
        self.assertAlmostEqual(row['delta_endpoint_projection_gain'],1.)
        self.assertAlmostEqual(row['delta_velocity_vs_correct_target_mse'],0.,places=25)

    def test_high_difference_ratio_can_point_to_wrong_target(self):
        a,b=self.correct()
        correct=self.metrics(a,b)
        wrong=self.metrics(-20*(self.b-self.a),20*(self.b-self.a))
        self.assertGreater(wrong['conditional_sensitivity_ratio'],correct['conditional_sensitivity_ratio'])
        self.assertLess(wrong['delta_endpoint_direction_cosine'],0)
        self.assertFalse(wrong['assignment_correct'])
        self.assertGreater(wrong['endpoint_correct_mse'],correct['endpoint_correct_mse'])

    def test_own_input_difference_is_not_pure_language_sensitivity(self):
        z=np.zeros_like(self.x);xa=self.t*z+(1-self.t)*self.a;xb=self.t*z+(1-self.t)*self.b
        # This model uses x alone. Own diagonal endpoints nevertheless look perfect.
        va=-xa/(1-self.t);vb=-xb/(1-self.t)
        own=self.metrics(va,vb,xa=xa,xb=xb,panel='own_input')
        common=self.metrics(va,va,xa=xa,xb=xa)
        self.assertIsNone(own['conditional_sensitivity_ratio'])
        self.assertGreater(own['output_difference_ratio'],.99)
        self.assertEqual(common['conditional_sensitivity_ratio'],0)
        self.assertEqual(common['delta_velocity_l2'],0)

    def test_zero_and_near_zero_cases_are_finite_and_explicit(self):
        zero=np.zeros_like(self.x)
        row=self.metrics(zero,zero,aa=self.a,ab=self.a)
        self.assertTrue(row['zero_symmetric_norm']);self.assertTrue(row['zero_target_separation'])
        self.assertIsNone(row['delta_endpoint_direction_cosine'])
        self.assertIsNone(row['delta_velocity_correct_target_direction_cosine'])
        json.dumps(row,allow_nan=False)
        tiny=self.a.copy();tiny[0,0]=1e-5
        self.assertTrue(self.metrics(zero,zero,ab=tiny)['near_zero_target_separation'])

    def test_padding_and_invalid_horizon_do_not_change_scored_metrics(self):
        va,vb=self.correct();baseline=self.metrics(va,vb)
        corrupt=[x.copy() for x in (va,vb,self.x,self.x,self.a,self.b)]
        for value in corrupt:value[:,14:]=np.nan;value[2,:14]+=100
        changed=diagnostic.condition_metrics(*corrupt,self.valid,self.t,panel='common_input')
        for key in ('conditional_sensitivity_ratio','endpoint_correct_mse','delta_endpoint_direction_cosine','valid14_overlap_sq','assignment_correct'):
            self.assertEqual(changed[key],baseline[key])
        corrupt[-1][2,:14]+=30
        changed2=diagnostic.condition_metrics(*corrupt,self.valid,self.t,panel='common_input')
        self.assertEqual(changed2['valid14_overlap_sq'],baseline['valid14_overlap_sq'])
        self.assertGreater(changed2['full_input14_overlap_sq'],baseline['full_input14_overlap_sq'])

    def test_wrong_common_input_or_empty_horizon_is_rejected(self):
        with self.assertRaises(ValueError):self.metrics(*self.correct(),xb=self.x+1)
        with self.assertRaises(ValueError):self.metrics(*self.correct(),valid_horizon=np.zeros(3,bool))

    def test_selection_is_metadata_only_and_missing_kind_is_explicit(self):
        meta=dict(pairs=[],groups=[],branches=[])
        for kind in ('arm','object','motion'):
            for i in range(3):
                n=len(meta['groups']);branch=len(meta['branches'])
                meta['groups'].append(dict(task=f'task{i%2}',actual_seed=200000+i,episode=i,group_id=str(n),physical_scope='scope'))
                meta['branches']+= [dict(caption='true'),dict(caption=kind)]
                meta['pairs'].append(dict(kind=kind+'|true',group_index=n,branch_a=branch,branch_b=branch+1))
        first=diagnostic.select_cases(meta,2)
        self.assertEqual(len(first),6)
        self.assertEqual([r['pair_index'] for r in first],[0,1,3,4,6,7])
        changed=copy.deepcopy(meta)
        for pair in changed['pairs']:pair['unrelated_model_score']=999
        self.assertEqual(first,diagnostic.select_cases(changed,2))
        changed['pairs']=changed['pairs'][:6]
        with self.assertRaisesRegex(ValueError,'FAIL_UNSUPPORTED.*motion'):
            diagnostic.select_cases(changed,2)
        self.assertEqual(len(diagnostic.select_cases(changed,2,('arm','object'))),4)

    def test_summary_keeps_own_input_panel_separate(self):
        row=self.metrics(*self.correct());common=dict(model='toy',kind='arm',time=self.t,panel='common_input',anchor=0,**row)
        own=dict(common,panel='own_input',anchor=None,conditional_sensitivity_ratio=None)
        result=diagnostic.summarize([common,own])
        self.assertEqual(len(result),2)
        self.assertIsNone(next(x for x in result if x['panel']=='own_input')['conditional_sensitivity_ratio_mean'])

    def test_default_plan_no_gpu_import_and_no_writes(self):
        code="import runpy,sys;p=sys.argv[1];sys.argv=[p];runpy.run_path(p,run_name='__main__');assert 'jax' not in sys.modules and 'torch' not in sys.modules"
        result=subprocess.run([sys.executable,'-c',code,str(HERE/'training/loss_variants/conditional_sensitivity.py')],check=True,text=True,capture_output=True)
        plan=json.loads(result.stdout)
        self.assertFalse(plan['gpu_used']);self.assertFalse(plan['writes'])
        self.assertTrue(plan['inference_only']);self.assertEqual(plan['optimizer_updates'],0)
        # Current validation source has no motion; PLAN must never silently shrink.
        self.assertIn(plan['status'],('FAIL_UNSUPPORTED','PLAN_READY'))


if __name__=='__main__':unittest.main()
