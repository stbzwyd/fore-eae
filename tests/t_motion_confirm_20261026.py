import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eval'))
import motion_confirm_20261026 as m
import pcc_confirm_v2_20261026 as c

class Tests(unittest.TestCase):
    def setUp(self):
        self.old=c.RUNS;c.RUNS=m.RUNS
        self.keys=m.panel_keys()
        rest=[('extra',i,0,'motion') for i in range(116)]
        self.arms={role:{key:dict(trivial=False,motion_follow=False,motion_pair='grasp->push',
            row=dict(instruction='fixed',frames=[{'verb':'grasp'}])) for key in self.keys+rest} for role in m.RUNS}
    def tearDown(self):c.RUNS=self.old
    def test_frozen_panel_keeps_all_original_tasks(self):
        self.assertEqual(len(self.keys),174)
        self.assertIn('move_pillbottle_pad',{k[0] for k in self.keys})
    def test_primary_not_replaced_by_full_motion(self):
        for role in ('candidate_s42','candidate_s43'):
            for key in self.keys:self.arms[role][key]['motion_follow']=True
        out=m.primary_statistics(self.arms,self.keys)
        self.assertEqual(out['primary']['n_rows'],174)
        self.assertEqual(out['primary']['status'],'POSITIVE')
        self.assertEqual(out['primary']['pooled_delta'],1.0)
        self.assertEqual(out['full_motion_secondary']['n_rows'],290)
    def test_uncovered_task_cannot_be_dropped(self):
        del self.arms['candidate_s43'][self.keys[-1]]
        with self.assertRaises(c.ProtocolReview):m.primary_statistics(self.arms,self.keys)
    def test_unknown_cannot_remove_difficult_rows(self):
        self.arms['candidate_s42'][self.keys[0]]['motion_follow']=None
        with self.assertRaises(c.ProtocolReview):m.primary_statistics(self.arms,self.keys)
    def test_changed_alternate_verb_rejected(self):
        self.arms['candidate_s42'][self.keys[0]]['motion_pair']='grasp->raise'
        with self.assertRaises(c.ProtocolReview):m.primary_statistics(self.arms,self.keys)
    def test_missing_results_wait_without_negative_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=m.assess(Path(tmp))
            self.assertEqual(result['status'],'WAITING_DATA')
            self.assertNotIn('primary',result)

if __name__=='__main__':unittest.main()
