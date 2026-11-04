"""Build fresh variant manifest from the same accepted scenes; CPU only."""
import argparse,json
from pathlib import Path
from prepare_eval import HERE,E,write,sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene-root',type=Path,required=True);p.add_argument('--models',type=Path,default=HERE/'MODEL_REGISTRY.json');p.add_argument('--select',default='ctrl42,fm42,bottleneck42');p.add_argument('--output',type=Path,required=True);p.add_argument('--machine',required=True);p.add_argument('--label',required=True);a=p.parse_args();root=a.scene_root.resolve();scenes=json.loads((root/'VARIANT_CASES.json').read_text());models=json.loads(a.models.read_text());old=json.loads((E/'eval/variant_expand_20261031/craft_manifest_r4.json').read_text());new={k:old[k]for k in ['execute','denoise_steps','horizon','replicate','excluded_tasks','expert_interpretation','primary_budget','success','goal_definition']}
 selected={k:models[k]for k in a.select.split(',')}
 if any(not v.get('checkpoint')for v in selected.values()):raise ValueError('Selected models must have completed checkpoint paths')
 new.update(protocol='scaleup1104_variant_fresh_v1',batch_id='scaleup1104_variant_'+a.label,machine=a.machine,scope='Six supported tasks,20 fresh scenes each,original and swapped hand; full fixed240 and expert feasible subset separate',cases=scenes['cases'],models=selected,scene_manifest=str(root/'MANIFEST.json'),scene_manifest_sha256=sha(root/'MANIFEST.json'),source_worker=str(E/'eval/variant_expand_20261031/craft_worker_r4.py'),source_worker_sha256=sha(E/'eval/variant_expand_20261031/craft_worker_r4.py'),approval='User approved larger training and evaluation,2026-11-04; no obsolete CRAFT full-loss dev gate',cases_per_model=240)
 write(a.output,new);print(json.dumps({'status':'READY_MANIFEST_NOT_LAUNCHED','path':str(a.output),'cases':len(new['cases'])}))
if __name__=='__main__':main()
