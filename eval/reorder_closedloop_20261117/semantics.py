"""Physical entity predicates. Duplicate actor display names never identify objects."""
import numpy as np

SEMANTICS_VERSION='contact_entities_v2'

def entity_of(value):
 # Actor wrappers carry Entity; articulation links/contact bodies carry Components.
 return getattr(value,'entity',value)

def gripper_entities(env,arm):
 links=[g[0].child_link for g in getattr(env.robot,arm+'_gripper')]
 articulation=getattr(env.robot,arm+'_entity',None)
 for name in getattr(env.robot,arm+'_fix_gripper_name',[]):
  link=articulation.find_link_by_name(name)
  if link is not None:links.append(link)
 result=[]
 for link in links:
  entity=entity_of(link)
  if not any(entity==other for other in result):result.append(entity)
 return result

def contacting_gripper_entities(env,arm,actor):
 target=entity_of(actor.actor);links=gripper_entities(env,arm);hit=[]
 for contact in env.scene.get_contacts():
  if not contact.points:continue
  a,b=[entity_of(x) for x in contact.bodies]
  other=b if a==target else a if b==target else None
  if any(other==link for link in links) and not any(other==x for x in hit):hit.append(other)
 return hit

def touches(env,arm,actor):return bool(contacting_gripper_entities(env,arm,actor))
def bell_gripper_links(env,arm):return gripper_entities(env,arm)

def block_goal(positions,order,stack,open_grippers):
 p=np.asarray([positions[k] for k in order]);delta=np.diff(p,axis=0)
 if not open_grippers:return False
 if stack:return bool(np.all(np.abs(delta[:,:2])<.03) and np.all(np.abs(delta[:,2]-.05)<.012))
 # RGB rows require horizontal spacing, not Euclidean xy separation <3cm.
 return bool(np.all(delta[:,0]>0) and np.all(delta[:,0]<.13) and np.all(np.abs(delta[:,1])<.03))

class Goals:
 def __init__(self,env,task):
  self.env,self.task=env,task;self.changed_seen=False;self.default_seen=False;self.last_holder=None;self.grasps=[];self.first_grasp=None
  self.default_arm=('left' if (env.bell if task=='click_bell' else env.box).get_pose().p[0]<0 else 'right') if task not in ['stack_blocks_three','blocks_ranking_rgb'] else None
  self.requested_arm=('right' if self.default_arm=='left' else 'left') if self.default_arm else None
  self.requested_receiver=self.default_arm if task=='handover_block' else None
 def sample(self):
  e=self.env;t=self.task
  if t in ['stack_blocks_three','blocks_ranking_rgb']:
   p={k:np.asarray(getattr(e,k).get_pose().p) for k in ['block1','block2','block3']};opened=e.is_left_gripper_open() and e.is_right_gripper_open()
   changed=block_goal(p,['block3','block2','block1'],t=='stack_blocks_three',opened);default=block_goal(p,['block1','block2','block3'],t=='stack_blocks_three',opened)
  elif t=='click_bell':
   point=np.asarray(e.bell.get_contact_point(0)[:3]);closed={a:bool(getattr(e,'is_'+a+'_gripper_close')()) for a in ['left','right']}
   near={a:float(np.linalg.norm(np.asarray(e.get_arm_pose(a))[:3]-point)) for a in closed};closest=min(near,key=near.get)
   hit={a:False for a in closed};links={a:bell_gripper_links(e,a) for a in closed}
   for c in e.scene.get_contacts():
    x,y=[b.entity for b in c.bodies];other=y if x==entity_of(e.bell.actor) else x if y==entity_of(e.bell.actor) else None
    for a in closed:
     if any(other==link for link in links[a]):
      hit[a]|=any(bool(np.all(np.abs(np.asarray(q.position)-point)<np.array([.025,.025,.03]))) for q in c.points)
   changed=hit[self.requested_arm] and closed[self.requested_arm] and closest==self.requested_arm
   default=hit[self.default_arm] and closed[self.default_arm] and closest==self.default_arm
  else:
   holders=[a for a in ['left','right'] if touches(e,a,e.box) and getattr(e,'is_'+a+'_gripper_close')()]
   if len(holders)==1:self.last_holder=holders[0]
   p=np.asarray(e.box.get_functional_point(0,'pose').p);target=np.asarray(e.target_box.get_functional_point(1,'pose').p)
   placed=bool(np.all(np.abs(p[:2]-target[:2])<.03) and abs(p[2]-target[2])<.01)
   changed=placed and self.last_holder==self.requested_receiver and getattr(e,'is_'+self.requested_receiver+'_gripper_open')()
   receiver='right' if self.default_arm=='left' else 'left'
   default=placed and self.last_holder==receiver and getattr(e,'is_'+receiver+'_gripper_open')()
  self.changed_seen|=bool(changed);self.default_seen|=bool(default)
  return bool(changed),bool(default)
 def sample_first_grasp(self,steps,command):
  if self.first_grasp is not None or self.task=='click_bell':return
  expected=next(([dict(arm=f['arm'],object=f['obj']) for f in step['frames'] if f['verb']=='grasp'] for step in steps if any(f['verb']=='grasp' for f in step['frames'])),[])
  objects=['block1','block2','block3'] if self.task in ['stack_blocks_three','blocks_ranking_rgb'] else ['box']
  observed=[]
  for arm in ['left','right']:
   if not getattr(self.env,'is_'+arm+'_gripper_close')():continue
   for key in objects:
    actor=getattr(self.env,key);hit=contacting_gripper_entities(self.env,arm,actor)
    if len(hit)>=2:observed.append(dict(arm=arm,object=key))
  if observed:
   self.first_grasp=dict(command=command,observed=observed,expected=expected,compliant=bool(expected and sorted((x['arm'],x['object']) for x in observed)==sorted((x['arm'],x['object']) for x in expected)),criterion='closed gripper and contact with at least two distinct configured gripper entities, including fixed links; independent of monitor.k')
 def record_grasp(self,step,frames,command):
  for f in frames:
   if f['verb']!='grasp':continue
   actor=getattr(self.env,f['obj']);arm=f['arm'];correct=touches(self.env,arm,actor)
   others=[k for k in ['block1','block2','block3'] if hasattr(self.env,k) and k!=f['obj']]
   wrong=any(touches(self.env,arm,getattr(self.env,k)) for k in others)
   self.grasps.append(dict(step=step,command=command,arm=arm,object=f['obj'],correct_contact=correct,other_block_contact=wrong,compliant=bool(correct and not wrong)))
 def report(self):
  changed,default=self.sample()
  return dict(semantics_version=SEMANTICS_VERSION,changed_sequence_success=self.changed_seen if self.task=='click_bell' else changed,default_sequence_success=self.default_seen if self.task=='click_bell' else default,changed_ever=self.changed_seen,default_ever=self.default_seen,last_sole_holder=self.last_holder,grasp_events=self.grasps,first_grasp=self.first_grasp,grasp_applicable=self.task!='click_bell')
