from reorder_common import *
import importlib.util
spec=importlib.util.spec_from_file_location('stepcmd_ci',E/'eval/stepcmd_closedloop_20261117/report.py');mod=importlib.util.module_from_spec(spec)
import sys
sys.path.insert(0,str(E/'eval/stepcmd_closedloop_20261117'));spec.loader.exec_module(mod);ci=mod.ci

def collect():
 rows=[];all_data={};examples=[]
 for t in TASKS:
  feasible=read(W/'experts'/t/'FEASIBILITY_COMPLETE.json').get('episodes',[])
  for m in MODELS:
   root=W/'runs_contact_v2'/m/t/'stepcmd'/'episodes'/t;d={int(p.parent.name[7:]):read(p) for p in root.glob('episode*/result.json') if read(p).get('complete')};all_data[t,m]=d
   control_root=W/'runs_contact_v2'/m/t/'original_stepcmd' if t=='handover_block' else PRIOR/'runs'/m/t/'stepcmd'
   controls=[read(control_root/'episodes'/t/f'episode{ep:03d}'/'result.json') for ep in sorted(d)]
   paired_control=[r for r in controls if r.get('complete')]
   grasp=[x for r in d.values() for x in r['semantic']['grasp_events']]
   rows.append(dict(task=t,model=m,expected=len(feasible),complete=len(d),changed_success=sum(r['semantic']['changed_sequence_success'] for r in d.values()),default_success=sum(r['semantic']['default_sequence_success'] for r in d.values()),default_only=sum(r['semantic']['default_sequence_success'] and not r['semantic']['changed_sequence_success'] for r in d.values()),neither=sum(not r['semantic']['default_sequence_success'] and not r['semantic']['changed_sequence_success'] for r in d.values()),both=sum(r['semantic']['default_sequence_success'] and r['semantic']['changed_sequence_success'] for r in d.values()),planned_grasp_events=sum(r['semantic']['expected_grasp_events'] for r in d.values()),grasp_events=len(grasp),grasp_compliant=sum(x['compliant'] for x in grasp),grasp_compliance_rate=(sum(x['compliant'] for x in grasp)/sum(r['semantic']['expected_grasp_events'] for r in d.values())) if sum(r['semantic']['expected_grasp_events'] for r in d.values()) else None,grasp_display='n/a' if t=='click_bell' else 'compliant/planned',first_grasp_applicable=t!='click_bell',first_grasp_observed=sum(r['semantic'].get('first_grasp') is not None for r in d.values()),first_grasp_compliant=sum(bool((r['semantic'].get('first_grasp') or {}).get('compliant')) for r in d.values()),first_grasp_denominator=len(d) if t!='click_bell' else None,mean_policy_calls=sum(len(r.get('calls',[])) for r in d.values())/len(d) if d else None,excluded=(t=='handover_block' and read(W/'experts'/t/'FEASIBILITY_COMPLETE.json').get('complete',False) and len(feasible)<20),original_stepcmd_complete=len(paired_control),original_stepcmd_success=sum(r['success'] for r in paired_control),missing_control=len(paired_control)<len(d),original_control_registered=True))
   for success in [True,False]:
    selected=[(ep,r) for ep,r in sorted(d.items()) if bool(r['semantic']['changed_sequence_success'])==success][:3]
    examples.extend(dict(task=t,model=m,episode=ep,success=success,video=str(root/f'episode{ep:03d}'/'evaluation.mp4')) for ep,r in selected)
 comparisons=[]
 for t in TASKS:
  for a,b in [('expanded_bn','expanded_plain'),('expanded_plain','B0')]:
   aa=all_data[t,a];bb=all_data[t,b];ep=sorted(aa.keys()&bb.keys());ds=[int(aa[e]['semantic']['changed_sequence_success'])-int(bb[e]['semantic']['changed_sequence_success']) for e in ep]
   comparisons.append(dict(task=t,comparison=a+'-'+b,n=len(ds),delta_pp=100*sum(ds)/len(ds) if ds else None,ci95=ci([ds]) if ds else None))
 atomic(W/'REPORT.json',dict(utc=now(),technical_history=dict(previous_directory=str(W/'runs'),invalid_previous_fields=['grasp_events','first_grasp','bell_contact_feasibility'],old_block_final_order_retained=True),status=read(W/'STATUS.json'),rows=rows,comparisons=comparisons,videos=examples,selection='first three successes/failures by episode; no cherry picking',missing_original_control=[]))
if __name__=='__main__':collect()
