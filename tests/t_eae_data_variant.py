"""CPU-only launcher contract: plan is inert and forwarded flags cannot start train."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/'training/eae_data_variant.py'


class Tests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory(prefix='data_root_launcher_',dir=ROOT/'scratch');self.base=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def command(self,mode,extra=()):
        return [sys.executable,'-B',str(ENTRY),'--mode',mode,'--lerobot-home',str(self.base/'lerobot'),'--dataset-cache',str(self.base/'cache'),'--']+list(extra)
    def test_plan_has_no_training_import_or_writes(self):
        r=subprocess.run(self.command('plan',['--mode','train','--variant','check','--exp-name','prepared']),capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr);d=json.loads(r.stdout)
        self.assertEqual(d['status'],'PLAN');self.assertFalse(d['gpu_used']);self.assertFalse(d['writes'])
        self.assertEqual(d['forwarded_argv'][:2],['--mode','train']);self.assertEqual(list(self.base.iterdir()),[])
    def test_forwarded_train_cannot_escape_default_inspect(self):
        r=subprocess.run(self.command('inspect',['--mode=train']),capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('cannot override',r.stderr)
    def test_train_requires_data_readiness_before_heavy_import(self):
        r=subprocess.run(self.command('train',['--variant','check','--exp-name','missing_ready']),capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('Base semantic readiness missing',r.stderr)
        self.assertEqual(list(self.base.iterdir()),[])


if __name__=='__main__':unittest.main(verbosity=2)
