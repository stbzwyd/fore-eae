"""Monotone caption monitor. No reset, expert-state substitution or extra physics."""
import sys
from reorder_common import E
sys.path.insert(0,str(E/'eval'))
import step_eval
from semantics import Goals
class Monitor:
 def __init__(self,env,initial,log,steps):
  self.bell_goals=Goals(env,'click_bell') if hasattr(env,'bell') else None
  self.log,self.steps=log,steps;self.k=0;self.events=[];self.trace=[]
  self.objects=[o for o in initial if o not in step_eval.step_captions.SCENERY]
  self.before=step_eval.snapshot(env,self.objects)[1]
 def caption(self):return self.steps[min(self.k,len(self.steps)-1)]['caption']
 def advance(self,env,command_count):
  state,poses=step_eval.snapshot(env,self.objects)
  self.trace.append(dict(commands=command_count,k=self.k,state=state,objects=poses))
  if self.k>=len(self.steps):return
  k=self.k
  ready=step_eval.step_success(env,self.log[k],self.steps[k]['frames'],self.before,self.objects,final=k==len(self.steps)-1)
  if self.bell_goals is not None and any(f['verb']=='press' for f in self.steps[k]['frames']):
   self.bell_goals.sample();ready=self.bell_goals.changed_seen
  if ready:
   self.events.append(dict(step=k,commands=command_count,caption=self.steps[k]['caption']))
   self.k+=1;self.before=step_eval.snapshot(env,self.objects)[1]
 def report(self):return dict(max_k=self.k,total_steps=len(self.steps),step_events=self.events)
