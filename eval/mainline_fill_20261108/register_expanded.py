from pathlib import Path
import copy,datetime,fcntl,json
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/p_continue_20261107'
def main():
 with (W/'registration.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=W/'MANIFEST.json';d=json.loads(p.read_text());names={j['name'] for j in d['jobs']};added=[]
  sources=['pnext_20261107_9000_e0_r0','pnext_20261107_9000_e0_r1']+['pnext_20261107_9000_hard_'+t for t in ['beat_block_hammer','blocks_ranking_size','move_can_pot']]
  for i,source in enumerate(sources):
   old=next(j for j in d['jobs'] if j['name']==source);desc=json.loads(Path(old['descriptor']).read_text());name=source.replace('pnext_20261107_9000','expandedbn_20261108')
   if name in names:continue
   desc.update(name=name,case='expanded_bn',checkpoint=str(E/'checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000'),service='scale',interface='bottleneck',checkpoint_evidence=[],total_training_updates=10000,batch_id='expandedbn_20261108_frozen_core_hard',out=str(W/'results/expanded_core'/name),port_base=61000+200*i,source_original_job=source)
   if desc.get('comparison_note'):desc['comparison_note']='Expanded bottleneck compared with existing P/bn on frozen scenes; recipe/data/budget differences labelled.'
   path=W/'descriptors'/(name+'.json');path.write_text(json.dumps(desc,indent=2)+'\n')
   d['jobs'].append(dict(name=name,kind='core',mainline_expanded=True,priority=[-1,i+1],summary=str(Path(desc['out'])/'summary.json'),descriptor=str(path),command=['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(H/'launch.py'),'--job',str(path),'--gpus','{gpu}','--sims-per-gpu','1']));added.append(name)
  tmp=p.with_suffix('.new');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
  out=E/'validation/results_20261108_2200/REGISTERED_EXPANDED_PANELS.json';out.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),added=added,total_jobs=len(d['jobs']),new_training=False,worker_sources_unchanged=True),indent=2)+'\n');print(out.read_text())
if __name__=='__main__':main()
