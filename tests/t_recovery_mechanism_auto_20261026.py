import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
auto=module('mechanism_auto',ROOT/'eval/recovery_mechanism_auto_20261026.py')
interaction=module('interaction_auto',ROOT/'validation/recovery_live_20261026/interaction_analyze.py')

def record(value=False,trivial=False,caption='fixed'):
 return dict(motion_follow=value,trivial=trivial,caption_signature=caption)
def arms():
 return {role:{('a',0,0,'motion'):record(),('a',1,0,'motion'):record(),
               ('b',0,0,'motion'):record(None)} for role in interaction.ROLES}

class AutomationTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(prefix='cpu_mechanism_',dir=ROOT/'validation/recovery_live_20261026');self.root=Path(self.tmp.name)
  self.patch=mock.patch.multiple(auto,ROOT=self.root,BASE=self.root/'own');self.patch.start()
 def tearDown(self):self.patch.stop();self.tmp.cleanup()
 def test_wrong_host_precedes_any_write(self):
  with mock.patch.object(auto.socket,'gethostname',return_value='A100'):
   with self.assertRaises(RuntimeError):auto.submit(self.root)
  self.assertEqual(list(self.root.iterdir()),[])
 def test_missing_panels_wait_without_cpu_launch(self):
  with mock.patch.object(auto.socket,'gethostname',return_value=auto.HOST),mock.patch.object(auto.subprocess,'Popen',side_effect=AssertionError('too early')):
   result=auto.submit(self.root)
  self.assertEqual({row['status'] for row in result.values()},{'WAITING_DATA'})
 def test_existing_launch_markers_cannot_be_blindly_repeated(self):
  for name in auto.JOBS:
   path=auto.BASE/'remote_jobs'/name/'launch.json';path.parent.mkdir(parents=True);path.write_text('{"status":"SUBMITTING"}')
  with mock.patch.object(auto.socket,'gethostname',return_value=auto.HOST),mock.patch.object(auto,'complete',return_value=True),mock.patch.object(auto.subprocess,'Popen',side_effect=AssertionError('duplicate')):
   result=auto.submit(self.root)
  self.assertEqual({row['status'] for row in result.values()},{'WAIT_CPU_SUBMISSION_REVIEW'})
 def test_source_mismatch_rejected_before_submission_marker(self):
  bundle=self.root/'bundle';bundle.mkdir();(bundle/'source.json').write_text(json.dumps({'files':{'wrong.py':'bad'}}))
  (self.root/'wrong.py').write_text('actual')
  with mock.patch.object(auto.socket,'gethostname',return_value=auto.HOST),mock.patch.object(auto,'complete',return_value=True),mock.patch.object(auto.subprocess,'Popen',side_effect=AssertionError('bad source')):
   with self.assertRaises(RuntimeError):auto.submit(bundle)
  self.assertFalse(any(auto.BASE.glob('remote_jobs/*/launch.json')))

class InteractionTests(unittest.TestCase):
 def test_default_eligibility_and_no_candidate_denominator_changes(self):
  panel=arms();keys=interaction.panel(panel,expected_rows=2);self.assertEqual(len(keys),2)
  panel['v2pcc'][keys[0]]['trivial']=True
  with self.assertRaises(ValueError):interaction.panel(panel,expected_rows=2)
 def test_caption_unknown_and_keyset_mismatches_rejected(self):
  for field,value in (('caption_signature','changed'),('motion_follow',None)):
   panel=arms();panel['ctrlpcc'][('a',0,0,'motion')][field]=value
   with self.assertRaises(ValueError):interaction.panel(panel,expected_rows=2)
  panel=arms();del panel['ctrl'][('a',0,0,'motion')]
  with self.assertRaises(ValueError):interaction.panel(panel,expected_rows=2)
 def test_four_model_shared_covariance_cancels(self):
  panel=arms();keys=interaction.panel(panel,expected_rows=2)
  for i,key in enumerate(keys):
   for role,value in zip(interaction.ROLES,([0,1,0,1] if i==0 else [1,0,1,0])):panel[role][key]['motion_follow']=bool(value)
  result=interaction.compute(panel,keys)
  self.assertEqual(result['interaction'],0);self.assertEqual(result['interaction_ci95'],[0,0])
 def test_task_strata_and_integer_difference_formula(self):
  keys=[('a',0,0,'motion'),('b',0,0,'motion'),('b',1,0,'motion')]
  panel={role:{key:record() for key in keys} for role in interaction.ROLES}
  panel['v2pcc'][keys[0]]['motion_follow']=True
  value=interaction.compute(panel,keys)
  self.assertEqual(value['interaction'],1/3);self.assertEqual(value['interaction_ci95'],[1/3,1/3])
  duplicate=interaction.compute(panel,keys+keys)
  self.assertEqual(value['interaction_ci95'],duplicate['interaction_ci95'])

if __name__=='__main__':unittest.main(verbosity=2)
