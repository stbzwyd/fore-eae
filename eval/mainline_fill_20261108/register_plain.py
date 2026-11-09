"""Dispatch the already-approved ready plain checkpoint using existing frozen protocols."""
from pathlib import Path
import datetime,fcntl,json
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/p_continue_20261107'
def main():
 with (W/'registration.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=W/'MANIFEST.json';d=json.loads(p.read_text());names={j['name']for j in d['jobs']};added=[];checkpoint=E/'checkpoints/pi05_aloha_full_base/scaleup_20261104_plain_s42/9000'
  assert (checkpoint/'params/_METADATA').exists() and(E/'transfers/plain_return_20261108/VERIFIED.json').exists()
  base=[j for j in d['jobs'] if j.get('mainline_expanded')]
  for i,old in enumerate(base):
   if not old['name'].startswith('expandedbn_'):continue
   src=json.loads(Path(old['descriptor']).read_text());name=old['name'].replace('expandedbn_20261108','expandedplain_20261109')
   if name in names:continue
   src.update(name=name,case='expanded_plain',checkpoint=str(checkpoint),service='scale',interface='raw_prefix',out=str(W/'results/expanded_plain_core'/name),port_base=30000+i*200,batch_id='expandedplain_20261109_frozen_core_hard')
   desc=W/'descriptors'/(name+'.json');desc.write_text(json.dumps(src,indent=2)+'\n')
   d['jobs'].append(dict(name=name,kind='core',mainline_expanded=True,assigned_host='a100-2',priority=[-3,i],summary=str(Path(src['out'])/'summary.json'),descriptor=str(desc),command=['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(H/'launch.py'),'--job',str(desc),'--gpus','{gpu}','--sims-per-gpu','1']));added.append(name)
  # Final variant and blank panels follow held8, using the same fixed scene lists.
  for j in list(d['jobs']):
   if not j['name'].startswith('idle1108_variant_expanded_bn_'):continue
   name=j['name'].replace('idle1108_variant_expanded_bn_','idle1109_variant_expanded_plain_')
   if name in names:continue
   old_desc=Path(j['command'][j['command'].index('--manifest')+1]);src=json.loads(old_desc.read_text());src['models']['expanded_plain']=dict(checkpoint=str(checkpoint),service='scale',interface='raw_prefix');desc=W/'descriptors'/(name+'.json');desc.write_text(json.dumps(src,indent=2)+'\n');out=W/'results/variant6_plain'/j['task']/'expanded_plain';cmd=list(j['command']);cmd[cmd.index('--manifest')+1]=str(desc);cmd[cmd.index('--model')+1]='expanded_plain';cmd[cmd.index('--output-root')+1]=str(out);cmd[cmd.index('--port')+1]=str(36000+len(added)*100)
   d['jobs'].append(dict(name=name,kind='variant',task=j['task'],model='expanded_plain',assigned_host='a100-1',idle_fill_addon=True,priority=[4,10+len(added)],summary=str(out/'validation/craft_variant_r4_20261101/expanded_plain/summary.json'),command=cmd));added.append(name)
  for condition in ['original','empty']:
   name='idle1109_blank_expanded_plain_'+condition
   if name in names:continue
   old=next(j for j in d['jobs']if j['name']=='idle1108_blank_expanded_bn_'+condition);src=json.loads(Path(old['descriptor']).read_text());src.update(name=name,model='expanded_plain',case='expanded_plain',checkpoint=str(checkpoint),service='scale',interface='raw_prefix',out=str(W/'results/blank'/name),port_base=39000+(0 if condition=='original' else 100));desc=W/'descriptors'/(name+'.json');desc.write_text(json.dumps(src,indent=2)+'\n');cmd=list(old['command']);cmd[cmd.index('--job')+1]=str(desc)
   d['jobs'].append(dict(old,name=name,summary=str(Path(src['out'])/'summary.json'),descriptor=str(desc),command=cmd));added.append(name)
  tmp=p.with_suffix('.new');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p);out=E/'validation/results_20261109_1000/PLAIN_FOLLOWUP_REGISTERED.json';out.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),added=added,total_jobs=len(d['jobs']),training_unchanged=True),indent=2)+'\n');print(out.read_text())
if __name__=='__main__':main()
