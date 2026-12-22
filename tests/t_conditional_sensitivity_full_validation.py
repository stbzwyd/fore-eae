"""CPU contracts for the NEW global protocol, sharding and dependent model n."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import conditional_sensitivity_full_validation as core
import conditional_sensitivity_full_analysis as analysis


class Tests(unittest.TestCase):
    def test_all_cases_exact_inventory_mixed_never_relabelled(self):
        meta=json.loads((core.PACK/'metadata.json').read_text())
        cases=core.select_all_cases(meta)
        self.assertEqual(len(cases),100)
        self.assertEqual(__import__('collections').Counter(r['kind'] for r in cases),dict(arm=24,object=43,motion=11,mixed=22))
        self.assertTrue(all(r['kind']=='mixed' for r in cases if r['pair_subtype']=='object|object'))
        self.assertEqual([r['pair_index'] for r in cases],list(range(100)))

    def test_fixed_eight_models_not_extended_by_optional_coverage(self):
        self.assertEqual(list(core.MODEL_SPECS),['b0','ctrl42','v2_42','v2_43','cknce42','ctrlpcc42','v2pcc42','v2pcc43'])
        self.assertTrue(set(core.EXTRA_COVERAGE).isdisjoint(core.MODEL_SPECS))

    def test_inventory_rejects_missing_duplicate_and_foreign_case(self):
        cases=[dict(pair_index=0,kind='arm',task='t',seed=200000)]
        plan=dict(model_order=list(core.MODEL_SPECS),cases=cases,times=[.99,.9],draws=1,panels=['common_input','own_input'],anchors=[0,1])
        rows=[dict(model=m,pair_index=i,draw=d,time=t,panel=p,anchor=a,kind='arm',task='t',seed=200000) for m,i,d,t,p,a in analysis.expected_inventory(plan)]
        self.assertEqual(len(analysis.verify_inventory(rows,plan)),48)
        with self.assertRaisesRegex(ValueError,'missing=1'):analysis.verify_inventory(rows[:-1],plan)
        with self.assertRaisesRegex(ValueError,'Duplicate'):analysis.verify_inventory(rows+[rows[0]],plan)
        wrong=copy.deepcopy(rows);wrong[0]['kind']='object'
        with self.assertRaisesRegex(ValueError,'metadata'):analysis.verify_inventory(wrong,plan)
        subset=list(core.MODEL_SPECS)[:2]
        self.assertEqual(len(analysis.verify_inventory([r for r in rows if r['model'] in subset],plan,subset)),12)

    def test_zero_response_stays_zero_in_direction_primary(self):
        z=np.zeros((3,32));b=z.copy();b[:,0]=1
        row=core.enriched_metrics(z,z,z,z,z,b,np.ones(3,bool),.99,panel='common_input')
        self.assertEqual(row['direction_alignment_score'],0.)
        self.assertIsNone(row['delta_endpoint_direction_cosine'])
        zero=core.enriched_metrics(z,z,z,z,z,z,np.ones(3,bool),.99,panel='common_input')
        self.assertIsNone(zero['direction_alignment_score'])

    def test_aggregation_equal_task_scene_not_pair_pseudoreplication(self):
        rows=[]
        for task,seed,pair,value in [('t1',200000,0,1.),('t1',200000,1,1.),('t2',200001,2,-1.)]:
            for anchor in (0,1):
                row=dict(model='b0',kind='arm',time=.99,panel='common_input',anchor=anchor,task=task,seed=seed,pair_index=pair,near_zero_target_separation=False,delta_velocity_l2=1.,training_common_gate_eligible=True)
                row.update({k:value for k in ('direction_alignment_score','conditional_sensitivity_ratio','endpoint_correct_mse','assignment_correct','delta_endpoint_projection_gain','correct_endpoint_relative_mse')});rows.append(row)
        groups=core.aggregate(rows);metric=groups[0]['metrics']['direction_alignment_score']
        self.assertEqual(metric['macro_task_scene_mean'],0.)
        self.assertAlmostEqual(metric['pair_mean'],1/3)
        self.assertEqual(metric['pairs'],3);self.assertEqual(metric['tasks'],2)

    def test_tie_rank_and_correlation_count_is_models(self):
        self.assertEqual(analysis.average_ranks([1,2,2,4]),[1,2.5,2.5,4])
        points=[dict(model=m,diagnostic=i,e0_rate=i/10) for i,m in enumerate(core.MODEL_SPECS)]
        result=analysis.correlations(points)
        self.assertEqual(result['n_models'],8);self.assertAlmostEqual(result['spearman'],1.)
        self.assertIsNone(result['pvalues']);self.assertIsNone(analysis.pearson([1,1,1],[1,2,3]))

    def test_official_panels_do_not_join_private_states(self):
        base=dict(key=['official',0,0,'motion'],condition='motion',caption_signature='same',trivial=False,trace_empty=False,motion_follow=True)
        records={'b0':dict(rows={tuple(base['key']):base}), 'ctrl42':dict(rows={tuple(base['key']):dict(base,motion_follow=False)})}
        panel=analysis.e0_panels(records)['motion']
        self.assertEqual(panel['n'],1);self.assertEqual(panel['models']['b0']['rate'],1.)
        self.assertEqual(panel['models']['ctrl42']['rate'],0.)
        bad=copy.deepcopy(records);bad['ctrl42']['rows'][tuple(base['key'])]['caption_signature']='different'
        with self.assertRaisesRegex(ValueError,'signature'):analysis.e0_panels(bad)

    def test_default_plan_is_cpu_only_and_global4800_rows(self):
        source=core.HERE/'conditional_sensitivity_full_validation.py'
        code="import runpy,sys;from pathlib import Path;p=sys.argv[1];sys.path.insert(0,str(Path(p).parent));sys.argv=[p];runpy.run_path(p,run_name='__main__');assert 'jax' not in sys.modules and 'torch' not in sys.modules"
        result=subprocess.run([sys.executable,'-B','-c',code,str(source)],check=True,text=True,capture_output=True)
        plan=json.loads(result.stdout)
        self.assertEqual(plan['expected_rows'],4800);self.assertEqual(plan['expected_primary_type_rows'],3744)
        self.assertFalse(plan['gpu_used']);self.assertFalse(plan['writes']);self.assertEqual(plan['optimizer_updates'],0)
        self.assertEqual(plan['times'],[.99,.9]);self.assertEqual(plan['draws'],1)


if __name__=='__main__':unittest.main()
