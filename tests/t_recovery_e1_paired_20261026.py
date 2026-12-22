import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'eval/recovery_e1_paired_20261026.py'
spec=importlib.util.spec_from_file_location('e1_paired',SOURCE)
e1=importlib.util.module_from_spec(spec);spec.loader.exec_module(e1)


def panel(value=0):return {role:{scene:value for scene in e1.SCENES} for role in e1.RUNS}


class E1Tests(unittest.TestCase):
    def test_both_replicates_stay_inside_scene_and_cancel(self):
        arms=panel()
        for i,scene in enumerate(sorted(e1.SCENES)):
            arms['reference_r0'][scene]=i%2
            arms['reference_r1'][scene]=1-i%2
            arms['candidate_r0'][scene]=1-i%2
            arms['candidate_r1'][scene]=i%2
        value=e1.statistics(arms)
        self.assertEqual(value['delta_ci95'],[0,0])
        self.assertEqual(value['reference_ci95'],[.5,.5])
        self.assertEqual(value['candidate_ci95'],[.5,.5])
        self.assertEqual(value['delta_one_sided95_lower'],0)
        self.assertTrue(value['excludes_decline_below_minus_5pp'])
        self.assertEqual(value['n_per_model'],320)
        self.assertEqual(value['bootstrap']['samples'],10000)

    def test_tasks_are_stratified_not_remixed(self):
        arms=panel()
        for scene in e1.SCENES:
            for role in ('candidate_r0','candidate_r1'):
                arms[role][scene]=int(scene[0]==e1.TASKS[0])
        value=e1.statistics(arms)
        self.assertEqual(value['delta'],.125)
        self.assertEqual(value['delta_ci95'],[.125,.125])
        self.assertEqual(value['delta_one_sided95_lower'],.125)

    def test_full_loss_does_not_pass_noninferiority(self):
        arms=panel()
        for role in ('reference_r0','reference_r1'):arms[role]=dict.fromkeys(e1.SCENES,1)
        value=e1.statistics(arms)
        self.assertEqual(value['delta_ci95'],[-1,-1])
        self.assertFalse(value['excludes_decline_below_minus_5pp'])

    def test_unpaired_unknown_and_missing_data_are_not_effect_estimates(self):
        arms=panel();del arms['candidate_r1'][next(iter(e1.SCENES))]
        with self.assertRaises(e1.Review):e1.statistics(arms)
        with tempfile.TemporaryDirectory(dir=ROOT/'validation/recovery_live_20261026') as tmp:
            result=e1.report(tmp)
            self.assertEqual(result['status'],'WAITING_DATA')
            self.assertNotIn('statistics',result)
            process=subprocess.run([sys.executable,'-S',str(SOURCE),'--plan','--results-root',tmp],
                                   check=True,capture_output=True,text=True)
            self.assertIn('WAITING_DATA',process.stdout)


if __name__=='__main__':unittest.main(verbosity=2)
