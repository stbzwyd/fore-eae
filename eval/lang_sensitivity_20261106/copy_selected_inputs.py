import pathlib,json,collections,subprocess,shlex,tarfile,io,hashlib
import numpy as np
E=pathlib.Path(__file__).resolve().parents[2];H=E/'eval/lang_sensitivity_20261106';W=E/'validation/lang_sensitivity_20261106/selected_input_transfer';W.mkdir(exist_ok=True,parents=True)
sel=json.loads((H/'PANEL.json').read_text());groups=collections.defaultdict(list)
for r in sel['samples']:
 if r.get('source_fallback'):groups[r['meta']].append(r)
S=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');mapping={};files=[]
for name,rows in groups.items():
 source=pathlib.Path(name);stem=source.stem;p=W/'beat_block_hammer'/source.name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(source.read_bytes());z=dict(np.load(source.with_suffix('.npz')))
 for k in ['head','left','right']:
  source_images=z[k];small=np.zeros_like(source_images)
  for r in rows:small[r['shot']]=source_images[r['shot']]
  assert all(np.array_equal(small[r['shot']],source_images[r['shot']]) for r in rows);z[k]=small
 np.savez_compressed(p.with_suffix('.npz'),**z);files.extend([p,p.with_suffix('.npz')]);mapping[name]=str(S/'validation/lang_sensitivity_20261106/selected_inputs/beat_block_hammer'/source.name)
stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w:gz') as tf:
 for p in files:tf.add(p,arcname=str(p.relative_to(W)))
payload=stream.getvalue();digest=hashlib.sha256(payload).hexdigest();(W/'INPUT_MAP.json').write_text(json.dumps(mapping,indent=2)+'\n')
script="""import pathlib,sys,hashlib,tarfile,io,json
S=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');d=sys.stdin.buffer.read();assert hashlib.sha256(d).hexdigest()=="""+repr(digest)+"""
r=S/'validation/lang_sensitivity_20261106/selected_inputs';r.mkdir(exist_ok=True,parents=True)
with tarfile.open(fileobj=io.BytesIO(d),mode='r:gz') as tf:
 for m in tf.getmembers():assert m.isfile() and not pathlib.Path(m.name).is_absolute() and '..' not in pathlib.Path(m.name).parts
 tf.extractall(r,filter='data')
print(json.dumps(dict(status='PASS',sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))))
"""
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','weight_destination','--command','python3 -c '+shlex.quote(script)],input=payload,capture_output=True,timeout=180);r.check_returncode();ack=json.loads(r.stdout);assert ack['sha256']==digest;(W/'TRANSFER_PASS.json').write_text(json.dumps(ack,indent=2)+'\n');print(json.dumps(ack),flush=True)
