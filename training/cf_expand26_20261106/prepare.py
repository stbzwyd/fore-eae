"""Freeze private pilot scenes; never edit the ready scale16 training pack."""
from pathlib import Path
import json,datetime,hashlib
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/cf_expand26_20261106'
def main():
 scan=json.loads((W/'SCAN.json').read_text());ready=[r['task'] for r in scan['tasks'] if r['ready_for_private_probe']]
 # Faster independent tasks first; every supported task retains exactly five fixed attempts.
 fast=['place_phone_stand','place_empty_cup','place_fan','hanging_mug','stamp_seal','place_a2b_left','place_a2b_right','shake_bottle_horizontally','open_laptop','open_microwave','press_stapler']
 tasks=[t for t in fast if t in ready]+[t for t in ready if t not in fast]
 index={r['task']:i for i,r in enumerate(scan['tasks'])}
 scenes=[dict(task=t,episode=ep,seed=4500000+index[t]*1000+ep) for t in tasks for ep in range(5)]
 old=json.loads((E/'validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json').read_text());assert not {s['seed'] for s in scenes}&{s['seed'] for s in old['scene_attempts']}
 assert not set(tasks)&set(scan['heldout_tasks'])
 data=dict(protocol='private_cf_fixed_attempts_v1',campaign='cf_expand26_20261106_probe',tasks=tasks,scene_attempts=scenes,results_path=str(E/'eval/results/cf_expand26_20261106_probe'),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),private_seed_reservation=[4500000,4525049],training_annotation_selection_only=True,heldout_tasks=scan['heldout_tasks'],probe_attempts_per_task=5,full_attempts_per_positive_task=50,bulk_rule='At least one checked followed arm/object variant on private pilot scenes; zero positives remain inconclusive, not physically impossible',unchanged_main_training_pack=str(E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1'))
 p=W/'PROBE_MANIFEST.json'
 if p.exists():
  prior=json.loads(p.read_text());assert prior['scene_attempts']==scenes and prior['tasks']==tasks
 else:p.write_text(json.dumps(data,indent=2)+'\n')
 print(json.dumps(dict(tasks=len(tasks),private_scene_attempts=len(scenes),manifest=str(p))))
if __name__=='__main__':main()
