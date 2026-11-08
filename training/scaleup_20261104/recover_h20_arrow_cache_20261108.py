"""Preserve malformed derived cache and retry the zero-update technical smoke."""
from pathlib import Path
import datetime,json,os,subprocess,time
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
W=S/'validation/scaleup_recovery_20261108'
H=E/'training/scaleup_20261104'
def main():
 probe=json.loads((W/'DATASET_ORDER_PROBE.json').read_text())
 good=probe['explicit_episode_order']
 assert good['frames']==good['metadata_frames']==549787
 assert good['metadata_boundary_bad']==good['index_nonsequential']==good['episode_decreases']==0
 root=S/'training/h20_public_base_20261026/lerobot/fore/robotwin2_clean50x50_official_pi05'
 meta=[json.loads(l) for l in (root/'meta/episodes.jsonl').read_text().splitlines()]
 info=json.loads((root/'meta/info.json').read_text())
 expected={root/info['data_path'].format(episode_chunk=int(m['episode_index'])//info['chunks_size'],episode_index=int(m['episode_index'])) for m in meta}
 actual=set((root/'data').rglob('*.parquet'))
 assert actual==expected,(len(actual),len(expected),list(actual-expected)[:5])
 all_files={p for p in (root/"data").rglob("*") if p.is_file()}
 assert all_files==expected,(len(all_files),list(all_files-expected)[:5])
 runtime=H/'runtime/arms/fm'
 assert json.loads((runtime/'CURRENT.json').read_text())['phase']=='FAILED'
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 archive=W/('cache_recovery_'+stamp);archive.mkdir()
 cache=S/'training/h20_public_base_20261026/hf_datasets_cache/parquet'
 moved=[]
 for p in list(cache.rglob('dataset_info.json')):
  d=json.loads(p.read_text())
  if d.get('splits',{}).get('train',{}).get('num_examples')!=550118:continue
  dst=archive/('bad_arrow_'+p.parent.parent.parent.name)
  p.parent.rename(dst);moved.append(dict(source=str(p.parent),archive=str(dst)))
 assert len(moved)<=1,moved
 assert moved or (W/"RAW_COPYING_FILE_CAUSE.json").exists()
 paths=[runtime/'jobs/fm_smoke50']+[runtime/n for n in ('CURRENT.json','CONTROLLER.json','SUPERVISOR.json')]
 for p in paths:
  if p.exists():p.rename(archive/p.name)
 (runtime/'CURRENT.json').write_text(json.dumps(dict(phase='QUEUED_AFTER_CACHE_RECOVERY',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive=str(archive)),indent=2)+'\n')
 with (W/('fm_cache_recovery_'+stamp+'.log')).open('x') as log:
  child=subprocess.Popen(['python3','-B','-u',str(H/'finite_queue.py'),'--arm','fm','--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=E)
 result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='REBUILD_CACHE_AND_RETRY_ZERO_UPDATE_SMOKE',bad_cache=moved,raw_parquet_files=len(actual),fresh_explicit_probe=good,controller_pid=child.pid,archive=str(archive),timestamp_checks_unchanged=True,training_recipe_unchanged=True)
 (W/'CACHE_RECOVERY.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
