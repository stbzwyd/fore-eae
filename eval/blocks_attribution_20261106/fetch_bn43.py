"""Copy only saved command/terminal evidence, never weights, for CPU attribution."""
import pathlib,json,subprocess,shlex,base64,hashlib,tarfile,io
E=pathlib.Path(__file__).resolve().parents[2];W=E/'validation/blocks_attribution_20261106'
code=r'''import pathlib,json,io,tarfile,base64,hashlib
import numpy as np
S=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=S/'validation/blocks_attribution_20261106';latest=json.loads((W/'LATEST.json').read_text());report=json.loads(pathlib.Path(latest['report']).read_text());rows=[r for r in report['rows'] if r['model']=='bn43' and r['run']=='bnsdev_20261104_bns43_control43_e1_r0'];assert len(rows)==20
stream=io.BytesIO();mapping={}
with tarfile.open(fileobj=stream,mode='w:gz') as tf:
 def add(name,data):
  info=tarfile.TarInfo(name);info.size=len(data);tf.addfile(info,io.BytesIO(data))
 for r in rows:
  src=pathlib.Path(r['source'])
  if not src.exists():src=pathlib.Path('/home/yandong.wang/a100root')/r['source'].lstrip('/')
  prefix=r['run']+'/blocks_ranking_size/episode'+str(r['episode']).zfill(3)
  for name in ['result.json','trajectory.npz','physical_trajectory.json']:add(prefix+'/'+name,src.with_name(name).read_bytes())
  with np.load(src.with_name('physical_trajectory.npz'),allow_pickle=False) as z:
   compact=io.BytesIO();np.savez_compressed(compact,command_actual_after=z['command_actual_after'],command_drive_after=z['command_drive_after']);add(prefix+'/physical_trajectory.npz',compact.getvalue())
  mapping[r['source']]=prefix+'/result.json'
data=stream.getvalue();print(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(),data=base64.b64encode(data).decode(),mapping=mapping,rows=rows)))
'''
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','weight_source','--command','/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python -B -c '+shlex.quote(code)],capture_output=True,text=True,timeout=180);r.check_returncode();v=json.loads(r.stdout);data=base64.b64decode(v['data']);assert hashlib.sha256(data).hexdigest()==v['sha256'];root=W/'source_packets';root.mkdir(exist_ok=True,parents=True)
with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tf:
 for item in tf.getmembers():
  assert item.isfile() and not pathlib.Path(item.name).is_absolute() and '..' not in pathlib.Path(item.name).parts
  p=root/item.name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(tf.extractfile(item).read())
mapping={src:str(root/name) for src,name in v['mapping'].items()};(W/'SOURCE_MAP.json').write_text(json.dumps(mapping,indent=2)+'\n');p=W/'REPLAY_PENDING.json';pending=json.loads(p.read_text());existing={r['source'] for r in pending['rows']};pending['rows'] += [r for r in v['rows'] if r['source'] not in existing];p.write_text(json.dumps(pending,indent=2)+'\n');(W/'BN43_PACKET_READY.json').write_text(json.dumps(dict(status='PASS',source_host='h20-4',bytes=len(data),sha256=v['sha256'],rows=len(v['rows']),derived_physical_fields=['command_actual_after','command_drive_after']))+'\n');print('BN43_PACKET_READY',len(data),len(v['rows']))
