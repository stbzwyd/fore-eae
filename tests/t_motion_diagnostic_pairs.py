"""NEW validation-only selector and scene isolation contract, no simulator/GPU."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training/loss_variants'))
import build_motion_diagnostic_pairs as b

class Tests(unittest.TestCase):
    def candidates(self):return [{'pair_id':'train','episode':0,'split':'train'}, {'pair_id':'val','episode':20,'split':'validation'},{'pair_id':'test','episode':25,'split':'test'}]
    def rows(self):return [dict(pair_id=c['pair_id'],split=c['split'],positive=True,status='positive_verified') for c in self.candidates()]
    def test_validation_selection_never_imports_train_or_test(self):
        out=b.select({'candidates':self.candidates()},{'results':self.rows()},'validation')
        self.assertEqual([c['pair_id'] for c,_ in out],['val'])
        with self.assertRaises(Exception):b.select({'candidates':self.candidates()},{'results':self.rows()},'train')
    def test_changed_split_or_duplicate_result_rejected(self):
        rows=self.rows();rows[1]['split']='train'
        with self.assertRaises(Exception):b.select({'candidates':self.candidates()},{'results':rows},'validation')
        rows=self.rows()+[self.rows()[1]]
        with self.assertRaises(Exception):b.select({'candidates':self.candidates()},{'results':rows},'validation')
    def test_only_actual_verified_positives_selected(self):
        rows=self.rows();rows[1]['status']='failure'
        with self.assertRaises(Exception):b.select({'candidates':self.candidates()},{'results':rows},'validation')
    def test_actual_scene_cannot_cross_splits_or_use_official_seed(self):
        assignments={};b.assert_scene_split(assignments,'task',200030,'train')
        b.assert_scene_split(assignments,'task',200030,'train')
        with self.assertRaises(Exception):b.assert_scene_split(assignments,'task',200030,'validation')
        with self.assertRaises(Exception):b.assert_scene_split(assignments,'task',30,'validation')
        b.assert_scene_split(assignments,'other_task',200030,'validation')

if __name__=='__main__':unittest.main()
