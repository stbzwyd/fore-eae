from types import SimpleNamespace as N
from replan import should_replan
from semantics import Goals
# An event invalidates the unexecuted predicted tail; taskcmd retains fixed chunks.
assert should_replan('stepcmd',0,1)
assert should_replan('original_stepcmd',0,1)
assert not should_replan('taskcmd',0,1)
assert not should_replan('stepcmd',1,1)
# First physical grasp is counted independently of the step monitor and actor display names.
actor1,actor2,actor3=object(),object(),object();fingers=[object(),object()]
contacts=[N(points=[1],bodies=[N(entity=actor1),N(entity=x)]) for x in fingers]
env=N(block1=N(actor=actor1),block2=N(actor=actor2),block3=N(actor=actor3),
 robot=N(left_gripper=[(N(child_link=N(entity=fingers[0])),)],right_gripper=[],left_fix_gripper_name=['fixed_finger'],right_fix_gripper_name=[],left_entity=N(find_link_by_name=lambda name:N(entity=fingers[1]))),
 scene=N(get_contacts=lambda:contacts),is_left_gripper_close=lambda:True,is_right_gripper_close=lambda:False)
g=Goals.__new__(Goals);g.env=env;g.task='stack_blocks_three';g.first_grasp=None
steps=[dict(frames=[dict(verb='grasp',arm='left',obj='block3')])]
g.sample_first_grasp(steps,7)
assert g.first_grasp['observed']==[dict(arm='left',object='block1')] and not g.first_grasp['compliant']
g.sample_first_grasp(steps,8);assert g.first_grasp['command']==7
contacts.pop();g.first_grasp=None;g.sample_first_grasp(steps,9);assert g.first_grasp is None
print('PASS immediate replan, taskcmd unchanged, wrong first grasp without step advance, one-finger contact rejected, Component-to-Entity normalization, fixed second finger included')
