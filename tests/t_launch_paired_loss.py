import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('new_loss_launcher',ROOT/'training/loss_variants/launch_paired_loss.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

class Tests(unittest.TestCase):
    def test_default_plan_does_not_import_training_stack(self):
        before=set(sys.modules)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            launcher.main(['--pair-mode','common','--pair-pack','/no/such/pack','--exp-name','plan_contract'])
        report=json.loads(out.getvalue());self.assertEqual(report['status'],'PLAN');self.assertFalse(report['writes'])
        self.assertFalse(any(x.startswith(('jax','torch','openpi','eae_config')) for x in set(sys.modules)-before))
    def test_missing_base_never_releases_training(self):
        old=launcher.ROOT
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'validation/loss_common_input_20261026') as d:
                launcher.ROOT=Path(d)
                with self.assertRaises(FileNotFoundError):launcher.require_base_ready()
        finally:launcher.ROOT=old
    def test_original_unverified_PASS_is_not_release(self):
        old=launcher.ROOT
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'validation/loss_common_input_20261026') as d:
                launcher.ROOT=Path(d);p=Path(d)/'training/h20_public_base_20261026/BASE_DATA_READY.json';p.parent.mkdir(parents=True)
                p.write_text(json.dumps({'status':'PASS','verified':False,'episodes':2500,'frames':549787}))
                with self.assertRaises(ValueError):launcher.require_base_ready()
        finally:launcher.ROOT=old
    def test_smoke_and_fresh_bind_actual_checkpoint_names(self):
        old=launcher.ROOT
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'validation/loss_common_input_20261026') as d:
                launcher.ROOT=Path(d)
                requested={'exp_name':'same_requested_name','pair_mode':'common'}
                smoke=types.SimpleNamespace(exp_name='smoke_same_requested_name_stamp',num_train_steps=50,checkpoint_dir=Path(d)/'smoke_ckpt')
                fresh=types.SimpleNamespace(exp_name='same_requested_name',num_train_steps=1000,checkpoint_dir=Path(d)/'fresh_ckpt')
                left=launcher.write_actual_launch(smoke,requested)
                right=launcher.write_actual_launch(fresh,requested)
                self.assertNotEqual(left,right)
                for config,path in [(smoke,left),(fresh,right)]:
                    receipt=json.loads((path/'LAUNCH.json').read_text())
                    self.assertEqual(receipt['actual_exp_name'],config.exp_name)
                    self.assertEqual(receipt['actual_checkpoint_dir'],str(config.checkpoint_dir))
                    self.assertEqual(receipt['actual_steps'],config.num_train_steps)
                with self.assertRaises(FileExistsError):launcher.write_actual_launch(fresh,requested)
        finally:launcher.ROOT=old
if __name__=='__main__':unittest.main()
