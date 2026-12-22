"""CPU-only motion plan/receipt boundary tests. No simulator, GPU or training imports."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('motion_contract', ROOT/'training/prepare_motion_pairs.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='motion_contract_', dir=ROOT/'scratch')
        self.root = Path(self.tmp.name)
        self.panel = self.root/'train_s200000'; self.panel.mkdir()
        (self.panel/'click_bell.json').write_text(json.dumps({'accepted':[{'seed':200000}]}))
        self.run = self.root/'private_cf'; self.scene = self.run/'click_bell/episode000'; self.scene.mkdir(parents=True)
        (self.scene/'expert.pkl').write_bytes(b'opaque cache: never unpickle')
        self.result = {'task':'click_bell','episode':0,'seed':200000,'steps':[
            {'caption':'press the bell with the right arm','frames':[{'verb':'press','arm':'right','obj':'bell'}],
             'counterfactuals':[{'kind':'motion','caption':'raise the right arm','frames':[{'verb':'raise','arm':'right'}]}]}]}
        self.save_source(); self.plan = m.make_plan([self.run], self.panel); self.candidate = self.plan['candidates'][0]
        self.plan_sha = 'a'*64; self.receipt_path = self.root/'pair_result.json'
        self.receipt = {'protocol':m.EXECUTION,'plan_sha256':self.plan_sha,
                        'simulation_verified':True,'simulation_status':'MEASURED','pair_valid':True,
                        **{k:copy.deepcopy(self.candidate[k]) for k in ('true','alternative','source','split')},
                        **{k:self.candidate[k] for k in ('pair_id','task','episode','seed','step')},'branches':{}}
        state = dict(control_qpos14=[0.]*14,physical_arm_qpos12=[0.]*12,physical_arm_qvel12=[0.]*12,
            ee=[[-.2,0.,1.,1.,0.,0.,0.],[.2,0.,1.,1.,0.,0.,0.]], objects={'bell':[.2,0.,.8,1.,0.,0.,0.]},
            object_velocities={'bell':{'linear':[0.]*3,'angular':[0.]*3}},
            closed=[False,False],entity_qpos={'left':[0.]*8,'right':[0.]*8},entity_qvel={'left':[0.]*8,'right':[0.]*8},capture_complete=True)
        for name, delta in [('true',-.05),('alternative',.05)]:
            branch = dict(status='success',can_follow=True,plan_success=True,semantic_success=True,preconditions_passed=True,
                initial_state=copy.deepcopy(state),preconditions={'near_target':True},checks={'target_contact_edge':True},planned_delta=.05,
                reset_replay=dict(independent=True,reset_id=name,replay_to_step=0,expert_sha256=self.candidate['source']['expert_sha256']))
            self.receipt['branches'][name] = branch
            self.write_suffix(name, delta)

    def tearDown(self): self.tmp.cleanup()
    def save_source(self): (self.scene/'result.json').write_text(json.dumps(self.result))
    def write_suffix(self,name,delta,static=False,missing=()):
        b=self.receipt['branches'][name];s=b['initial_state'];n=3
        q=np.tile(s['control_qpos14'],(n,1));ee=np.tile(np.array(s['ee']),(n,1,1));ee[-1,1,2]+=0 if static else delta
        values=dict(qpos=q,ee=ee,closed=np.tile(s['closed'],(n,1)),object_names=np.array(['bell']),
            physical_arm_qpos=np.tile(s['physical_arm_qpos12'],(n,1)),physical_arm_qvel=np.tile(s['physical_arm_qvel12'],(n,1)),
            object_poses=np.tile(np.array([s['objects']['bell']]),(n,1,1)),shot_frames=np.arange(n),
            target_contact=np.zeros((n,2,1),bool),
            **{k:np.zeros((n,2,2,3),np.uint8) for k in ('head','left','right')})
        if name=='true':values['target_contact'][-1,1,0]=True
        for key in missing:values.pop(key)
        p=self.root/(name+'.npz');np.savez(p,**values);b['artifact']={'path':str(p),'sha256':m.digest(p)}
    def validate(self):return m.validate_execution(self.candidate,self.receipt,self.receipt_path,self.plan_sha,m.THRESHOLDS)
    def test_plan_never_declares_positive(self):
        self.assertEqual(self.plan['positive_count'],0);self.assertFalse(self.plan['train_data_modified']);self.assertEqual(self.candidate['split'],'train')
    def test_registered_splits_group_by_episode(self):
        self.assertEqual([m.split_for(x) for x in [19,20,24,25,29,30,39,40]],['train','validation','validation','test','test','reserve','reserve','excluded'])
    def test_official_path_forbidden(self):
        with self.assertRaises(m.Contract):m.private_path(self.root/'official_dev8')
    def test_official_seed_forbidden(self):
        self.result['seed']=100000;self.save_source()
        with self.assertRaises(m.Contract):m.make_plan([self.run],self.panel)
    def test_panel_seed_mismatch_forbidden(self):
        self.result['seed']=200001;self.save_source()
        with self.assertRaises(m.Contract):m.make_plan([self.run],self.panel)
    def test_changed_source_rejected(self):
        (self.scene/'expert.pkl').write_bytes(b'changed')
        with self.assertRaises(m.Contract):m.verify_plan(self.plan)
    def test_multiframe_candidate_preserved_blocked(self):
        self.result['steps'][0]['frames'].append({'verb':'retract','arm':'left'});self.save_source()
        p=m.make_plan([self.run],self.panel);self.assertEqual(len(p['candidates']),1);self.assertEqual(p['candidates'][0]['plan_status'],'blocked')
    def test_valid_pair_requires_full_recorded_evidence(self):
        v=self.validate();self.assertTrue(v['true']['actual_motion']);self.assertTrue(v['alternative']['actual_motion'])
    def test_two_resets_required(self):
        self.receipt['branches']['alternative']['reset_replay']['reset_id']='true'
        with self.assertRaises(m.Contract):self.validate()
    def test_plan_sha_required(self):
        self.receipt['plan_sha256']='wrong'
        with self.assertRaises(m.Contract):self.validate()
    def test_synthetic_execution_never_positive(self):
        self.receipt.update(simulation_verified=False,simulation_status='SYNTHETIC_CPU_ONLY',pair_valid=False)
        with self.assertRaises(m.Contract):self.validate()
    def test_incomplete_capture_never_positive(self):
        self.receipt['branches']['true']['initial_state']['capture_complete']=False
        with self.assertRaises(m.Contract):self.validate()
    def test_weak_vertical_motion_rejected(self):
        self.write_suffix('true',-.015)
        with self.assertRaises(m.Contract):self.validate()
    def test_failure_not_positive(self):
        self.receipt['branches']['alternative']['status']='failure'
        with self.assertRaises(m.Contract):self.validate()
    def test_complete_articulated_state_required(self):
        del self.receipt['branches']['true']['initial_state']['entity_qvel']
        with self.assertRaises((m.Contract,KeyError)):self.validate()
    def test_control14_not_claimed_real(self):
        b=self.receipt['branches']['true']['initial_state'];b['qpos']=b.pop('control_qpos14')
        with self.assertRaises(m.Contract):self.validate()
    def test_initial_velocity_mismatch_rejected(self):
        self.receipt['branches']['alternative']['initial_state']['physical_arm_qvel12'][0]=.001
        with self.assertRaises(m.Contract):self.validate()
    def test_static_raise_cannot_be_positive(self):
        self.write_suffix('alternative',0,static=True)
        with self.assertRaises(m.Contract):self.validate()
    def test_press_without_contact_edge_rejected(self):
        self.receipt['branches']['true']['checks']['target_contact_edge']=False
        with self.assertRaises(m.Contract):self.validate()
    def test_empty_preconditions_rejected(self):
        self.receipt['branches']['true']['preconditions']={}
        with self.assertRaises(m.Contract):self.validate()
    def test_raw_contact_required_even_if_success_flags_true(self):
        self.write_suffix('true',-.05,missing=('target_contact',))
        with self.assertRaises(m.Contract):self.validate()
    def test_physical_suffix_required(self):
        self.write_suffix('true',-.05,missing=('physical_arm_qpos',))
        with self.assertRaises(m.Contract):self.validate()
    def test_physical_suffix_start_must_match_capture(self):
        b=self.receipt['branches']['true'];path=Path(b['artifact']['path'])
        with np.load(path) as z:values={k:z[k] for k in z.files}
        values['physical_arm_qvel'][0,0]=.01;np.savez(path,**values);b['artifact']['sha256']=m.digest(path)
        with self.assertRaises(m.Contract):self.validate()
    def test_no_raw_contact_cannot_fake_press(self):
        b=self.receipt['branches']['true'];path=Path(b['artifact']['path'])
        with np.load(path) as z: values={k:z[k] for k in z.files}
        values['target_contact'][:]=False;np.savez(path,**values);b['artifact']['sha256']=m.digest(path)
        with self.assertRaises(m.Contract):self.validate()
    def test_closed_close_rejected(self):
        c=self.candidate['alternative']['frames'][0];c['verb']='close';b=self.receipt['branches']['alternative'];b['initial_state']['closed'][1]=True
        self.receipt['alternative']=copy.deepcopy(self.candidate['alternative'])
        self.write_suffix('alternative',.05)
        with self.assertRaises(m.Contract):self.validate()
    def test_suffix_sha_verified(self):
        self.receipt['branches']['true']['artifact']['sha256']='wrong'
        with self.assertRaises(m.Contract):self.validate()
    def test_full_frame_rgb_required(self):
        self.write_suffix('true',-.05,missing=('left',))
        with self.assertRaises(m.Contract):self.validate()
    def test_quaternion_sign_equivalence(self):
        b=self.receipt['branches']['alternative']['initial_state'];b['ee'][0][3]=-1;b['objects']['bell'][3]=-1
        self.write_suffix('alternative',.05);self.assertTrue(self.validate()['alternative']['actual_motion'])
    def test_pending_missing_receipts_never_positive(self):
        p=self.root/'empty';p.mkdir();v=m.validate_plan_results(self.plan,self.plan_sha,p)
        self.assertEqual(v['summary']['counts'],{'pending':1});self.assertEqual(v['summary']['positive_count'],0)
    def test_failed_execution_is_retained(self):
        self.receipt['branches']['alternative'].update(status='failure',can_follow=False)
        self.receipt_path.write_text(json.dumps(self.receipt));v=m.validate_plan_results(self.plan,self.plan_sha,self.receipt_path)
        self.assertEqual(v['summary']['counts'],{'failure':1});self.assertFalse(v['results'][0]['positive']);self.assertIn('receipt_sha256',v['results'][0])
    def test_output_is_never_overwritten(self):
        out=self.root/'new';m.write_new(out,'plan.json',self.plan)
        with self.assertRaises(FileExistsError):m.write_new(out,'plan.json',self.plan)
    def push_fixture(self):
        self.candidate['true']['frames']=[dict(verb='grasp',arm='right',obj='bell')]
        self.candidate['alternative']['frames']=[dict(verb='push',arm='right',obj='bell')]
        for name in ('true','alternative'):
            self.receipt[name]=copy.deepcopy(self.candidate[name])
            b=self.receipt['branches'][name];b['initial_state']['control_qpos14'][13]=1.
            b['preconditions']=dict(gripper_initially_open=True,target_not_held=True)
            b['checks']=dict(target_contact=True,target_contact_edge=True)
            self.write_suffix(name,0)
            p=Path(b['artifact']['path'])
            with np.load(p) as z:v={k:z[k] for k in z.files}
            v['target_contact'][-1,1,0]=True
            if name=='true':v['closed'][-1,1]=True;v['qpos'][-1,13]=0.
            else:v['object_poses'][-1,0,0]+=.04
            np.savez(p,**v);b['artifact']['sha256']=m.digest(p)
    def test_push_raw_positive_and_legacy_plan_preserved(self):
        self.push_fixture();self.assertTrue(self.validate()['alternative']['actual_motion'])
        legacy=m.make_plan([self.run],self.panel);legacy['protocol']=m.LEGACY_PROTOCOL;legacy['thresholds']=m.LEGACY_THRESHOLDS
        m.verify_plan(legacy)
    def test_push_partial_closure_rejected(self):
        self.push_fixture();b=self.receipt['branches']['alternative'];p=Path(b['artifact']['path'])
        with np.load(p) as z:v={k:z[k] for k in z.files}
        v['qpos'][-1,13]=.7;np.savez(p,**v);b['artifact']['sha256']=m.digest(p)
        with self.assertRaisesRegex(m.Contract,'partially closed'):self.validate()
    def test_push_lifted_target_rejected(self):
        self.push_fixture();b=self.receipt['branches']['alternative'];p=Path(b['artifact']['path'])
        with np.load(p) as z:v={k:z[k] for k in z.files}
        v['object_poses'][-1,0,2]+=.04;np.savez(p,**v);b['artifact']['sha256']=m.digest(p)
        with self.assertRaisesRegex(m.Contract,'lifted/dropped'):self.validate()
    def test_push_without_raw_contact_rejected(self):
        self.push_fixture();b=self.receipt['branches']['alternative'];p=Path(b['artifact']['path'])
        with np.load(p) as z:v={k:z[k] for k in z.files}
        v['target_contact'][:]=False;np.savez(p,**v);b['artifact']['sha256']=m.digest(p)
        with self.assertRaisesRegex(m.Contract,'raw new target contact'):self.validate()


if __name__=='__main__':unittest.main(verbosity=2)
