import unittest
from controller import Controller

def snapshot(x=0,z=.8,contact=None,openness=None,goal=False):
 return dict(actor=[x,0,z],target=[.2,0,.75],contact=contact or dict(left=False,right=False),actual_openness=openness or dict(left=1,right=1),ee=dict(left=[x,0,z],right=[x,0,z]),goal=goal)
class Tests(unittest.TestCase):
 def test_no_contact_proximity_cannot_grasp(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(x=.15,z=.9,openness=dict(left=0,right=0)));self.assertFalse(c.grasp['left']);self.assertEqual(c.phase(),'grasp')
 def test_incidental_other_contact_not_failure(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(contact=dict(left=True,right=True),openness=dict(left=.2,right=1)));c.update(snapshot(x=.15,z=.85,contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));self.assertTrue(c.verdict(True)['constrained_success']);self.assertTrue(c.verdict(True)['other_arm_target_contact'])
 def test_wrong_arm_carry_rejected(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(contact=dict(left=False,right=True),openness=dict(left=1,right=.2)));c.update(snapshot(x=.15,z=.9,contact=dict(left=False,right=True),openness=dict(left=1,right=.2)));self.assertTrue(c.verdict(True)['other_arm_substitution']);self.assertFalse(c.verdict(True)['constrained_success'])
 def test_current_state_phase_and_loss_recovery(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));self.assertEqual(c.phase(),'lift');c.update(snapshot(x=.1,z=.86,contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));self.assertEqual(c.phase(),'place');c.update(snapshot(x=.1,z=.8));self.assertEqual(c.phase(),'grasp')
 def test_goal_alone_not_hand_success(self):
  c=Controller('beat_block_hammer','right',[0,0,.8]);c.update(snapshot(goal=True));self.assertIsNone(c.verdict(True)['constrained_success'])
 def test_hammer_requires_held_strike(self):
  c=Controller('beat_block_hammer','left',[0,0,.8]);c.update(snapshot(contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));c.update(snapshot(z=.87,contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));c.update(snapshot(z=.85,contact=dict(left=True,right=False),openness=dict(left=.2,right=1),goal=True));self.assertTrue(c.verdict(True)['constrained_success'])
if __name__=='__main__':unittest.main()
