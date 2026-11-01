"""Single-arm full-task extension; decisions use current physical state only."""
import importlib.util
from pathlib import Path
_spec=importlib.util.spec_from_file_location('variant_frozen_r3',Path(__file__).resolve().parents[1]/'variant_task_20261029/controller_r3.py')
_old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_old)
CONFIG=dict(_old.CONFIG,press_xy_alarm=.03,press_xy_bell=.025,press_z=.03,hover_xy=.08,hover_z=.15)
ARMS=_old.ARMS
distance=_old.distance
ACTORS={'beat_block_hammer':'hammer','move_pillbottle_pad':'pillbottle','move_can_pot':'can','move_stapler_pad':'stapler','click_alarmclock':'alarm','click_bell':'bell'}
class Controller(_old.Controller):
 def __init__(self,task,requested_arm,initial_position,initial_openness=None):
  self.native_task=task
  super().__init__('beat_block_hammer' if task=='beat_block_hammer' else 'move_pillbottle_pad',requested_arm,initial_position,initial_openness)
  self.pressed={a:False for a in ARMS}
 def update(self,s):
  if not self.native_task.startswith('click_'):return super().update(s)
  self.last=s
  for a in ARMS:
   self.contact_seen[a]|=bool(s['contact'][a])
   if s.get('button_contact',{}).get(a,False) and not self.pressed[a]:
    self.pressed[a]=True;self.events.append(dict(tick=s.get('tick'),command=s.get('command'),arm=a,press=True))
  self.goal_seen|=bool(s['goal'])
 def operated(self,arm):
  return self.pressed[arm] if self.native_task.startswith('click_') else super().operated(arm)
 def phase(self):
  if not self.native_task.startswith('click_'):return super().phase()
  if self.goal_seen:return 'done'
  if self.last is None:return 'hover'
  ee=self.last['ee'][self.arm];button=self.last['button']
  return 'press' if distance(ee[:2],button[:2])<=CONFIG['hover_xy'] and abs(ee[2]-button[2])<=CONFIG['hover_z'] else 'hover'
 def prompt(self):
  a=self.arm;p=self.phase();t=self.native_task
  if t in ('beat_block_hammer','move_pillbottle_pad'):return super().prompt()
  if t.startswith('click_'):
   obj='alarm clock' if t=='click_alarmclock' else 'bell'
   return f'move the {a} arm toward the alarm clock' if p=='hover' and t=='click_alarmclock' else f'move the {a} gripper above the bell' if p=='hover' else f'press the {obj} with the {a} arm'
  obj=ACTORS[t];target='next to the pot' if t=='move_can_pot' else 'on the pad'
  return {'grasp':f'grasp the {obj} with the {a} arm','lift':f'lift the {obj} with the {a} arm','place':f'place the {obj} {target} with the {a} arm','release':f'release the {obj} from the {a} gripper','done':f'Finish placing the {obj} {target} using the {a} arm.'}[p]
 def verdict(self,original_goal):
  v=super().verdict(original_goal);v['press']=dict(self.pressed);return v
