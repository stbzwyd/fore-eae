"""CPU-only dispatch policy tests; never inspect or alter GPU processes."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

import coverage_drain_20261109 as d


class DrainTests(unittest.TestCase):
    def setUp(self):
        self.policy=d.read(d.POLICY)

    def test_expanded_plain_whitelist(self):
        for name in ['expandedplain_20261109_e0_r0','expandedplain_20261109_e0_r1',
                     'expandedplain_20261109_core_e1_r0','expandedplain_20261109_hard_move_can_pot']:
            self.assertTrue(d.allow_new('p_continue','a100-2',name,self.policy))
        for name in ['idle1109_variant_expanded_plain_move_pillbottle_pad','idle1109_blank_expanded_plain_empty']:
            self.assertTrue(d.allow_new('p_continue','a100-1',name,self.policy))

    def test_low_priority_paused(self):
        for scope,name in [('unseen_added8','unseen1106_expanded_plain_place_can_basket_r0'),
                           ('unseen_held8','unseen1106_P_adjust_bottle_r0'),
                           ('scaleup50','scene_adjust_bottle'),('legacy_hard','bn42_old'),
                           ('p_continue','idle1108_blank_expanded_bn_empty')]:
            self.assertFalse(d.allow_new(scope,'a100-1',name,self.policy))

    def test_host_binding_and_h20_unchanged(self):
        self.assertFalse(d.allow_new('p_continue','a100-1','expandedplain_20261109_e0_r0',self.policy))
        self.assertTrue(d.allow_new('legacy_hard','h20-4','old_job',self.policy))

    def test_both_complete_auto_release_failure_does_not(self):
        with tempfile.TemporaryDirectory() as folder:
            paths=[Path(folder)/'plain.json',Path(folder)/'bn.json']
            policy=dict(self.policy,release_after_complete=list(map(str,paths)),release_by_placement=[])
            paths[0].write_text(json.dumps({'status':'COMPLETE'}))
            paths[1].write_text(json.dumps({'status':'FAILED'}))
            self.assertTrue(d.active(policy))
            paths[1].write_text(json.dumps({'status':'COMPLETE'}))
            self.assertFalse(d.active(policy))
            self.assertTrue(d.allow_new('scaleup50','a100-3','scene_x',policy))

    def test_h20_requires_both_exact_final_verified_returns(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); entries=[]
            for name in ['plain','bn']:
                entries.append(dict(name=name,a100_terminal=str(root/(name+'_terminal.json')),
                    h20_verified=str(root/(name+'_verified.json')),final_checkpoint=str(root/name/'9000')))
            placement=root/'placement.json'
            placement.write_text(json.dumps({'jobs':{name:{'cluster':'h20'} for name in ['plain','bn']}}))
            policy=dict(self.policy,placement_path=str(placement),release_by_placement=entries)
            self.assertTrue(d.active(policy))
            for index, entry in enumerate(entries):
                Path(entry['h20_verified']).write_text(json.dumps(dict(status='PARAMS_ASSETS_PROMOTED',checkpoint=entry['final_checkpoint'])))
                self.assertEqual(d.active(policy),index==0)
            Path(entries[1]['h20_verified']).write_text(json.dumps(dict(status='PARAMS_ASSETS_PROMOTED',checkpoint=str(root/'bn'/'4000'))))
            self.assertTrue(d.active(policy))
            Path(entries[1]['h20_verified']).write_text(json.dumps(dict(status='COMPLETE',checkpoint=entries[1]['final_checkpoint'])))
            self.assertTrue(d.active(policy))

    def test_placement_selects_receipt_and_rejects_unknown_cluster(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);entries=[]
            for name in ['plain','bn']:
                entry=dict(name=name,a100_terminal=str(root/(name+'_terminal.json')),
                    h20_verified=str(root/(name+'_verified.json')),final_checkpoint=str(root/name/'9000'))
                Path(entry['a100_terminal']).write_text(json.dumps({'status':'COMPLETE'}))
                entries.append(entry)
            placement=root/'placement.json';policy=dict(self.policy,placement_path=str(placement),release_by_placement=entries)
            placement.write_text(json.dumps({'jobs':{'plain':{'cluster':'a100'},'bn':{'cluster':'h20'}}}))
            self.assertTrue(d.active(policy)) # Stale A100 COMPLETE cannot release a selected H20 arm.
            Path(entries[1]['h20_verified']).write_text(json.dumps(dict(status='PARAMS_ASSETS_PROMOTED',checkpoint=entries[1]['final_checkpoint'])))
            self.assertFalse(d.active(policy))
            placement.write_text(json.dumps({'jobs':{'plain':{'cluster':'a100'},'bn':{'cluster':'a100'}}}))
            self.assertFalse(d.active(policy))
            Path(entries[1]['a100_terminal']).write_text(json.dumps({'status':'FAILED'}))
            self.assertTrue(d.active(policy))
            placement.write_text(json.dumps({'jobs':{'plain':{'cluster':'unknown'},'bn':{'cluster':'h20'}}}))
            self.assertTrue(d.active(policy))

    def test_disable_restores_prior_dispatch_and_input_state_is_unchanged(self):
        policy=dict(self.policy,enabled=False)
        job={'name':'old_eval','status':'RUNNING','pid':123}
        before=copy.deepcopy(job)
        self.assertTrue(d.allow_new('unseen_added8','a100-2',job,policy))
        self.assertEqual(job,before)

    def test_changed_controllers_parse(self):
        for path in ['eval/unseen_e0_20261106/controller.py','eval/p_continue_20261107/controller.py',
                     'eval/hard_pool_20261105/hard_queue.py','validation/scaleup_20261104/eval_queue.py']:
            tree=ast.parse((d.E/path).read_text())
            self.assertTrue(any(isinstance(node,ast.Attribute) and node.attr=='allow_new' for node in ast.walk(tree)),path)


if __name__=='__main__':unittest.main(verbosity=2)
