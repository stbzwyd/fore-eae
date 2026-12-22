import unittest
from controller_r3 import Controller
from test_controller import snapshot
import test_controller as original_tests
original_tests.Controller=Controller
class R3Tests(unittest.TestCase):
 def test_wide_bottle_relative_closure(self):
  c=Controller('move_pillbottle_pad','right',[0,0,.74],dict(left=.986,right=.986));c.update(snapshot(z=.74,contact=dict(left=False,right=True),openness=dict(left=.99,right=.73)));self.assertEqual(c.phase(),'lift');c.update(snapshot(x=.15,z=.79,contact=dict(left=False,right=True),openness=dict(left=.99,right=.73)));self.assertTrue(c.verdict(True)['constrained_success'])
 def test_closed_incidental_other_touch_has_no_substitution_credit(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));c.update(snapshot(x=.1,z=.86,contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));c.update(snapshot(x=.2,z=.86,contact=dict(left=True,right=True),openness=dict(left=.2,right=.2)));self.assertTrue(c.verdict(True)['constrained_success']);self.assertFalse(c.verdict(True)['other_arm_substitution']);self.assertFalse(c.lift['right'])
 def test_object_moved_before_new_contact_not_transport_credit(self):
  c=Controller('move_pillbottle_pad','left',[0,0,.8]);c.update(snapshot(x=.2,z=.9,contact=dict(left=True,right=False),openness=dict(left=.2,right=1)));self.assertFalse(c.transport['left']);self.assertIsNone(c.verdict(True)['constrained_success'])
if __name__=='__main__':unittest.main()
