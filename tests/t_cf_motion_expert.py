"""CPU synthetic contract tests; never imports/starts RoboTwin, CUDA or a policy."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('motion_generator',ROOT/'eval/cf_motion_expert.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def state():
    return dict(control_qpos14=[0.]*14,physical_arm_qpos12=[0.]*12,physical_arm_qvel12=[0.]*12,
        entity_qpos={'left':[0.]*8,'right':[0.]*8},entity_qvel={'left':[0.]*8,'right':[0.]*8},
        ee=[[0.,0.,.20,1.,0.,0.,0.],[0.,0.,.20,1.,0.,0.,0.]],closed=[True,True],
        objects={'bell':[0.,0.,0.,1.,0.,0.,0.]},object_velocities={'bell':{'linear':[0.,0.,0.],'angular':[0.,0.,0.]}},
        target_contact={side:{'bell':False} for side in ('left','right')},capture_complete=True)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='synthetic_motion_',dir=ROOT/'scratch');self.base=Path(self.tmp.name)
        true=dict(caption='press bell',frames=[dict(verb='press',arm='left',obj='bell')]);alt=dict(caption='raise arm',frames=[dict(verb='raise',arm='left')])
        self.result=self.base/'result.json';self.result.write_text(json.dumps(dict(task='click_bell',episode=0,seed=200000,steps=[dict(**true,counterfactuals=[dict(kind='motion',**alt)])])))
        self.panel=self.base/'panel.json';self.panel.write_text(json.dumps(dict(task='click_bell',accepted=[dict(seed=200000)])))
        self.expert=self.base/'expert.pkl';self.expert.write_bytes(b'NOT A PICKLE: dry-run must never deserialize this')
        source={kind+'_'+key:value for kind,p in [('result',self.result),('panel',self.panel),('expert',self.expert)] for key,value in [('path',str(p)),('sha256',m.sha(p))]}
        self.c=dict(pair_id='synthetic_pair',task='click_bell',episode=0,seed=200000,step=0,source=source,true=true,alternative=alt,motion_type='press_to_raise',plan_status='candidate',split='train')
        self.plan=self.base/'plan.json';self.plan.write_text(json.dumps(dict(protocol='motion_pair_plan_v1',candidates=[self.c])))
    def tearDown(self):self.tmp.cleanup()
    def prepared(self):return dict(candidate=self.c,recipe=m.recipe(self.c),plan_sha256='synthetic_plan')
    def branches(self):
        out={}
        for name,dz in [('true',-.04),('alternative',.04)]:
            start=state();end=copy.deepcopy(start);end['ee'][0][2]+=dz
            if name=='true':end['target_contact']['left']['bell']=True
            out[name]=dict(initial_state=start,frames=[start,end],images={},plan_success=True,preconditions={'near_target':True,'start_without_target_contact':True},planned_delta=.045,
                reset_replay=dict(independent=True,reset_id=name,replay_to_step=0,expert_sha256=self.c['source']['expert_sha256']))
        return out
    def writer(self,path,frames,images):path.write_bytes(b'synthetic trace');return dict(path=str(path),sha256=m.sha(path))
    def test_private_preflight_and_default_dryrun_no_sim_import(self):
        result=subprocess.run([sys.executable,'-B',str(ROOT/'eval/cf_motion_expert.py'),'--plan',str(self.plan)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);value=json.loads(result.stdout)
        self.assertEqual(value['status'],'DRY_RUN');self.assertEqual(value['simulation'],'UNVERIFIED');self.assertEqual(value['candidates'][0]['recipe']['status'],'candidate')
        self.assertEqual(sorted(p.name for p in self.base.iterdir()),['expert.pkl','panel.json','plan.json','result.json'])
    def test_official_seed_rejected_before_cache(self):
        self.c['seed']=100000
        with self.assertRaisesRegex(ValueError,'200000'):m.validate_candidate(self.c)
    def test_source_hash_change_rejected(self):
        self.expert.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):m.validate_candidate(self.c)
    def test_private_panel_mismatch_rejected(self):
        self.panel.write_text(json.dumps(dict(task='click_bell',accepted=[dict(seed=200001)])));self.c['source']['panel_sha256']=m.sha(self.panel)
        with self.assertRaisesRegex(ValueError,'panel identity'):m.validate_candidate(self.c)
    def test_caption_mismatch_rejected(self):
        self.c['alternative']['caption']='invented'
        with self.assertRaisesRegex(ValueError,'counterfactual'):m.validate_candidate(self.c)
    def test_forbidden_eval_path(self):
        with self.assertRaises(ValueError):m.under_run(ROOT/'eval/results/s3_cf_official_dev8/result.json')
    def test_release_close_noop_and_reverse_press_preserved(self):
        for a,b in [('release','close'),('raise','press')]:
            c=copy.deepcopy(self.c);c['true']['frames'][0]['verb']=a;c['alternative']['frames'][0]['verb']=b
            self.assertEqual(m.recipe(c)['status'],'precondition')
    def test_static_hover_target_rejected(self):
        c=copy.deepcopy(self.c);c['true']['frames'][0]['verb']='hover';c['alternative']['frames'][0]['verb']='grasp'
        self.assertEqual(m.recipe(c)['status'],'precondition')
    def test_true_and_alternative_live_calls_preserve_source(self):
        args={'arm_tag':'left','z':-.045,'move_axis':'world'};calls=[('move_by_displacement',args)]
        self.assertEqual(m.branch_call('signed_vertical','true',calls,state(),'left','bell')[1]['z'],-.045)
        self.assertEqual(m.branch_call('signed_vertical','alternative',calls,state(),'left','bell')[1]['z'],.045);self.assertEqual(args['z'],-.045)
    def test_unsupported_primitive_or_coordinate_axis_refused(self):
        for calls in [[],[('move_to_pose',{})],[('move_by_displacement',{'z':-.045,'move_axis':'arm'})]]:
            with self.assertRaises(ValueError):m.branch_call('signed_vertical','true',calls,state(),'left','bell')
    def test_press_requires_new_contact_and_real_depth(self):
        data=self.branches()['true'];checks,_=m.semantic_checks(self.c,'true',data['frames'],data['preconditions'],.045)
        self.assertTrue(checks['semantic_success']);self.assertTrue(checks['target_contact_edge'])
        data['frames'][-1]['ee'][0][2]=.18
        self.assertFalse(m.semantic_checks(self.c,'true',data['frames'],data['preconditions'],.045)[0]['semantic_success'])
    def test_sticky_task_success_or_old_contact_not_new_press(self):
        data=self.branches()['true'];data['frames'][0]['target_contact']['left']['bell']=True
        data['frames'][-1]['stage_success_tag']=True
        self.assertFalse(m.semantic_checks(self.c,'true',data['frames'],data['preconditions'],.045)[0]['semantic_success'])
    def test_raise_cannot_pass_by_stalling(self):
        data=self.branches()['alternative'];data['frames'][-1]['ee'][0][2]=.20
        self.assertFalse(m.semantic_checks(self.c,'alternative',data['frames'],data['preconditions'],.045)[0]['semantic_success'])
    def test_empty_preconditions_cannot_pass(self):
        data=self.branches()['true']
        self.assertFalse(m.semantic_checks(self.c,'true',data['frames'],{},.045)[0]['semantic_success'])
    def test_same_start_includes_velocities_not_only_pose(self):
        a=state();b=copy.deepcopy(a);self.assertTrue(m.compare_starts(a,b)['passed'])
        b['entity_qvel']['left'][0]=.001;self.assertFalse(m.compare_starts(a,b)['passed'])
    def test_unknown_velocity_cannot_pass(self):
        a=state();b=copy.deepcopy(a);b['object_velocities']['bell']['linear']=None;b['capture_complete']=False
        self.assertFalse(m.compare_starts(a,b)['passed'])
    def test_quaternion_sign_equivalence(self):
        a=state();b=copy.deepcopy(a);b['objects']['bell'][3:]=[-1.,0.,0.,0.]
        self.assertTrue(m.compare_starts(a,b)['passed'])
    def test_mock_success_never_counts_as_sim_positive(self):
        records=self.branches();backend=types.SimpleNamespace(kind='synthetic',run_branch=lambda _,n:records[n])
        result=m.collect_pair(self.prepared(),backend,self.base/'output',self.writer)
        self.assertTrue(all(b['status']=='success' for b in result['branches'].values()));self.assertFalse(result['pair_valid']);self.assertFalse(result['simulation_verified'])
        self.assertTrue((self.base/'output/pair_result.json').exists())
    def test_fake_live_kind_cannot_promote_synthetic_data(self):
        records=self.branches();backend=types.SimpleNamespace(kind='robotwin_live',run_branch=lambda _,n:records[n])
        result=m.collect_pair(self.prepared(),backend,self.base/'fake_live',self.writer)
        self.assertTrue(all(b['status']=='success' for b in result['branches'].values()))
        self.assertFalse(result['simulation_verified']);self.assertFalse(result['pair_valid']);self.assertEqual(result['simulation_status'],'SYNTHETIC_CPU_ONLY')
    def test_uninitialized_real_class_cannot_claim_runtime_ready(self):
        records=self.branches();backend=m.RobotwinBackend.__new__(m.RobotwinBackend);backend.run_branch=lambda _,n:records[n]
        result=m.collect_pair(self.prepared(),backend,self.base/'uninitialized',self.writer)
        self.assertFalse(result['simulation_verified']);self.assertFalse(result['pair_valid'])
    def test_failed_branch_kept_and_other_reset_still_runs(self):
        records=self.branches();calls=[]
        def run(_,name):
            calls.append(name)
            if name=='true':records[name]['plan_success']=False
            return records[name]
        result=m.collect_pair(self.prepared(),types.SimpleNamespace(kind='synthetic',run_branch=run),self.base/'output',self.writer)
        self.assertEqual(calls,['true','alternative']);self.assertEqual(result['branches']['true']['outcome'],'plan_failed');self.assertFalse(result['pair_valid'])
    def test_same_reset_id_and_existing_attempt_refused(self):
        records=self.branches();records['alternative']['reset_replay']['reset_id']='true'
        backend=types.SimpleNamespace(kind='synthetic',run_branch=lambda _,n:records[n]);result=m.collect_pair(self.prepared(),backend,self.base/'output',self.writer)
        self.assertFalse(result['independent_reset_replay'])
        with self.assertRaises(FileExistsError):m.collect_pair(self.prepared(),backend,self.base/'output',self.writer)
    def test_blocked_coverage_does_not_call_backend(self):
        prepared=self.prepared();prepared['recipe']=dict(status='unsupported',reason='synthetic unsupported')
        def no_call(*args):raise AssertionError('blocked candidate entered sim')
        result=m.collect_pair(prepared,types.SimpleNamespace(kind='synthetic',run_branch=no_call),self.base/'output',self.writer)
        self.assertEqual(result['branches']['true']['outcome'],'unsupported');self.assertFalse(result['pair_valid'])
    def test_real_npz_writer_persists_raw_contact_edge(self):
        try:import numpy as np
        except ImportError:self.skipTest('Run full CPU writer tests with robotwin-sim Python')
        data=self.branches()['true'];images={key:[np.zeros((2,2,3),np.uint8)]*2 for key in ('head','left','right')}
        path=self.base/'trace.npz';record=m.save_trace(path,data['frames'],images)
        with np.load(path,allow_pickle=False) as z:
            self.assertEqual(z['target_contact'].shape,(2,2,1));self.assertEqual(z['target_contact'][:,0,0].tolist(),[False,True])
            self.assertEqual(z['qpos'].shape,(2,14));self.assertEqual(z['ee'].shape,(2,2,7));self.assertEqual(z['shot_frames'].tolist(),[0,1])
        self.assertTrue(record['rgb_complete'])
        with self.assertRaises(FileExistsError):m.save_trace(path,data['frames'],images)
    def test_partial_render_failure_keeps_physics_and_marks_incomplete(self):
        try:import numpy as np
        except ImportError:self.skipTest('Run full CPU writer tests with robotwin-sim Python')
        data=self.branches()['true'];path=self.base/'partial.npz';record=m.save_trace(path,data['frames'],{})
        self.assertFalse(record['rgb_complete'])
        with np.load(path,allow_pickle=False) as z:self.assertEqual(z['target_contact'].shape,(2,2,1));self.assertEqual(z['head'].size,0)
    def test_push_requires_horizontal_contact_motion_and_never_closes(self):
        c=copy.deepcopy(self.c);c['true']['frames'][0]['verb']='grasp';c['alternative']['frames']=[dict(verb='push',arm='left',obj='bell')]
        a=state();a['closed'][0]=False;a['control_qpos14'][6]=1.
        b=copy.deepcopy(a);b['objects']['bell'][0]=.04;b['target_contact']['left']['bell']=True
        pre=dict(gripper_initially_open=True,target_not_held=True)
        self.assertTrue(m.semantic_checks(c,'alternative',[a,b],pre)[0]['semantic_success'])
        b['closed'][0]=True
        self.assertFalse(m.semantic_checks(c,'alternative',[a,b],pre)[0]['semantic_success'])
        b['closed'][0]=False;b['control_qpos14'][6]=.7
        self.assertFalse(m.semantic_checks(c,'alternative',[a,b],pre)[0]['semantic_success'])
    def test_push_cannot_pass_by_grasp_lift_or_old_contact(self):
        c=copy.deepcopy(self.c);c['alternative']['frames']=[dict(verb='push',arm='left',obj='bell')]
        a=state();a['closed'][0]=False;a['control_qpos14'][6]=1.
        b=copy.deepcopy(a);b['objects']['bell'][0]=.04;b['objects']['bell'][2]=.04;b['target_contact']['left']['bell']=True
        pre=dict(gripper_initially_open=True,target_not_held=True)
        self.assertFalse(m.semantic_checks(c,'alternative',[a,b],pre)[0]['semantic_success'])
        b['objects']['bell'][2]=0.;a['target_contact']['left']['bell']=True
        self.assertFalse(m.semantic_checks(c,'alternative',[a,b],pre)[0]['semantic_success'])
    def test_push_primitive_keeps_original_grasp_and_opens_alternative(self):
        a=state();a['closed'][0]=False;a['control_qpos14'][6]=1.
        calls=[('grasp_actor',dict(actor='actor_object',arm_tag='left',pre_grasp_dis=.09))]
        true=m.branch_call('grasp_push','true',calls,a,'left','bell')
        alt=m.branch_call('grasp_push','alternative',calls,a,'left','bell')
        self.assertNotIn('gripper_pos',true[1]);self.assertEqual(alt[1]['gripper_pos'],1.)
        self.assertTrue(all(alt[2].values()));self.assertNotIn('gripper_pos',calls[0][1])
    def test_same_named_other_object_contact_is_not_target_contact(self):
        class Entity:
            name='box'
        target=Entity();other=Entity();finger=object()
        contact=types.SimpleNamespace(points=[1],bodies=[types.SimpleNamespace(entity=other),types.SimpleNamespace(entity=finger)])
        env=types.SimpleNamespace(bell=types.SimpleNamespace(actor=target),robot=types.SimpleNamespace(left_gripper=[(types.SimpleNamespace(child_link=finger),1.,0.)]),scene=types.SimpleNamespace(get_contacts=lambda:[contact]))
        self.assertFalse(m.identity_gripper_contact(env,'left','bell'))
        contact.bodies[0].entity=target;self.assertTrue(m.identity_gripper_contact(env,'left','bell'))
    def test_plan_selection_filters_do_not_relabel_or_deserialize(self):
        self.assertEqual(len(m.load_plan(self.plan,motion_type='press_to_raise',tasks={'click_bell'},limit=1)),1)
        for kwargs in [dict(motion_type='grasp_to_push'),dict(tasks={'other_task'}),dict(exclude_pair_ids=['synthetic_pair'])]:
            with self.assertRaisesRegex(ValueError,'No matching candidates'):m.load_plan(self.plan,**kwargs)

if __name__=='__main__':unittest.main(verbosity=2)
