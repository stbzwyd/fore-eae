#!/usr/bin/env python3
"""CPU-only CF10 fallback checks; never calls --run or starts GPU/children."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'eval'))
import g4_cf10_fallback as f

class Checks(unittest.TestCase):
    def test_actual_recipe(self):
        d=f.validate_data_and_recipe();self.assertEqual((d['batch_size'],d['seed'],d['steps'],d['episodes'],d['pcc_weight']),(64,42,5000,[0,1,2],0.0))
    def test_actual_command(self):
        c=f.train_command();self.assertEqual(c[c.index('--exp-name')+1],'g4_v2_cf10_s42');self.assertNotIn('--resume',c)
    def test_wrong_seed_rejected(self):
        c=f.command(f.ARM);c[c.index('--seed')+1]='43'
        with patch.object(f,'command',return_value=c),self.assertRaises(ValueError):f.train_command()
    def test_pcc_override_rejected(self):
        c=f.command(f.ARM)+['--override','ck_pc_w=0.3']
        with patch.object(f,'command',return_value=c),self.assertRaises(ValueError):f.train_command()
    def test_resume_rejected(self):
        c=f.command(f.ARM)+['--resume']
        with patch.object(f,'command',return_value=c),self.assertRaises(ValueError):f.train_command()
    def test_d6_false_rejected(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_cf10_',dir=ROOT/'validation') as t:
            p=Path(t)/'d6.json';p.write_text(json.dumps({'D6_episode_subset':{'passed':False,'episodes':[0,1,2]}}))
            with patch.object(f,'D6',p),self.assertRaises(ValueError):f.validate_data_and_recipe()
    def test_wrong_episodes_rejected(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_cf10_',dir=ROOT/'validation') as t:
            p=Path(t)/'d6.json';p.write_text(json.dumps({'D6_episode_subset':{'passed':True,'episodes':[0,1,3]}}))
            with patch.object(f,'D6',p),self.assertRaises(ValueError):f.validate_data_and_recipe()

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    raise SystemExit(0 if result.wasSuccessful() else 1)
