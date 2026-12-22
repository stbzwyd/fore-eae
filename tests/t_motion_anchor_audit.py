"""CPU tests for fork indexing and rejecting false same-state anchors."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training/loss_variants'))
import motion_anchor_audit as a

class Tests(unittest.TestCase):
    def test_state_row_to_action_index_and_window_boundaries(self):
        matching=np.ones(100,bool)
        # State row51 is action index50. An H50 chunk from obs1 contains it,
        # whereas obs0 ends at state50 and must not claim it.
        got=a.anchors_containing_action(50,50,matching)
        self.assertEqual(got,list(range(1,51)))
        self.assertEqual(a.anchors_containing_action(2,50,matching),[0,1,2])
    def test_same_control_does_not_prove_same_images_or_physical_state(self):
        q=np.zeros((4,14));rgb_a=np.zeros((4,2,2,3),np.uint8);rgb_b=rgb_a.copy();rgb_b[1,0,0,0]=1
        qvel_a=np.zeros((4,12));qvel_b=qvel_a.copy();qvel_b[2,0]=1e-3
        policy=a.frame_equal(q,q)&a.frame_equal(rgb_a,rgb_b)
        physical=a.frame_equal(qvel_a,qvel_b,1e-6)
        self.assertEqual(a.anchors_containing_action(2,50,policy&physical),[0])
        self.assertTrue(a.frame_equal(q,q).all())
    def test_only_initial_full_state_receipt_cannot_certify_later_anchor(self):
        matching=np.ones(100,bool);full=np.zeros(100,bool);full[0]=True
        fork=a.fork_record(np.r_[np.zeros(60),np.ones(40)],0.,50,matching,matching,full)
        self.assertEqual(fork['state_row'],60);self.assertEqual(fork['action_index'],59)
        self.assertEqual(fork['certified_full_initial_state_anchors'],[])
        self.assertEqual(fork['legal_policy_observation_anchors'],list(range(10,60)))
    def test_numeric_joint_difference_is_separate_from_gripper_event(self):
        q=np.zeros((90,14));other=q.copy();other[3:,0]=2e-5;other[60:,6]=.5
        gap=np.abs(q-other)
        self.assertEqual(a.first(gap.max(1)>1e-6),3)
        self.assertEqual(a.first(gap[:,6]>.05),60)
        self.assertEqual(a.first(gap.max(1)>1e-3),60)
    def test_sustained_crossing_does_not_label_single_frame_bump(self):
        self.assertEqual(a.first_sustained([False,True,False,True,True,True]),3)
        self.assertIsNone(a.first_sustained([False,True,False]))
    def test_quaternion_sign_flip_is_same_physical_pose(self):
        x=np.array([[[1.,2.,3.,1.,0.,0.,0.]]]);y=x.copy();y[...,3:]*=-1
        self.assertFalse(a.frame_equal(x,y)[0]);self.assertTrue(a.pose_equal(x,y)[0])
        y[...,0]+=.01;self.assertFalse(a.pose_equal(x,y)[0])
    def test_norm_gap_uses_real14_and_single_epsilon(self):
        stats={'norm_stats':{'actions':{'q01':[-.3]*14,'q99':[1.4]*14}}}
        x=np.arange(42,dtype=np.float32).reshape(3,14)*.01;y=x+.002
        got=a.norm_gap(x,y,stats)
        expected=(x.astype(np.float64)-y.astype(np.float64))*2/(np.array([1.4]*14)-np.array([-.3]*14)+1e-6)
        np.testing.assert_array_equal(got,expected)
        with self.assertRaises(ValueError):a.norm_gap(x,y,{'norm_stats':{'actions':{'q01':[0]*32,'q99':[1]*32}}})
    def test_later_state_reconvergence_does_not_infer_common_prefix(self):
        equal=np.array([True,True,False,False,True])
        self.assertEqual(a.prefix_length(equal),2)
        self.assertEqual(a.anchors_containing_action(4,5,equal),[0,1,4])
    def test_no_fork_is_not_an_anchor_and_nonfinite_trace_rejected(self):
        self.assertEqual(a.anchors_containing_action(None,50,np.ones(4,bool)),[])
        with self.assertRaises(ValueError):a.frame_equal(np.array([[np.nan]]),np.zeros((1,1)))

if __name__=='__main__':unittest.main()
