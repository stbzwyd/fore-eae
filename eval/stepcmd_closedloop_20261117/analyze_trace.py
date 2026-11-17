"""Post-hoc persistent placement checks; never affects the online step judge."""
from closed_common import *
def analyze(path,task):
 path=Path(path);dest=path.parent/'completed_relation_check.json'
 if dest.exists():return read(dest)
 d=read(path)
 if not d:return dict(status='TRACE_MISSING')
 traces=d['trace'];by_command={r['commands']:r for r in traces};events=[];established=0
 for event in d['events']:
  k=event['step'];when=event['commands'];start=by_command.get(when)
  if not start:continue
  for f in d['expert_steps'][k]['frames']:
   if f.get('verb')!='place' or f.get('relation') not in ['on','next_to'] or not f.get('target'):continue
   obj,target=f['obj'],f['target'];relation=f['relation']
   expert=d['expert_log'][k]['actors_after'];direction=1 if expert[obj][0]>=expert[target][0] else -1
   def holds(row):
    p=row['objects'][obj];q=row['objects'][target];v=[p[i]-q[i] for i in range(3)]
    if relation=='on':return abs(v[0])<.025 and abs(v[1])<.025 and abs(v[2]-.05)<.012
    return 0<direction*v[0]<.13 and abs(v[1])<.03
   if not holds(start):continue
   established+=1
   first=next((r for r in traces if r['commands']>when and not holds(r)),None)
   if first:events.append(dict(completed_step=k,object=obj,target=target,relation=relation,completed_at=when,first_violation_at=first['commands'],current_k_at_violation=first['k']))
 result=dict(status='MEASURED' if established else 'NO_ESTABLISHED_PERSISTENT_PLACE_RELATION',task=task,established_relations=established,completed_place_relation_later_violated=bool(events),events=events,scope='stack/row persistent spatial relations only; grasp loss/other failures require video review',manual_review='PENDING')
 atomic(dest,result);return result
