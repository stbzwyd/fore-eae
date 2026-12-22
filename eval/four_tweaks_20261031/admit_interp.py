"""Wait for real checkpoint/service acceptance, then append one immutable queue revision."""
import datetime,fcntl,hashlib,json,os,time,uuid
from pathlib import Path
E=Path(__file__).resolve().parents[2];Q=E/'eval/a100_eval_20261030';I=E/'eval/interp_20261031';R=E/'validation/four_tweaks_20261031/admission'
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def ready():
 return read(I/'READY.json').get('status','').startswith('PASS') and read(I/'SERVICE_ACCEPTANCE.json').get('status')=='PASS'
def jobs():
 template=read(Q/'manifest.frozen.json')['jobs'][2];panel=dict(root=str(E/'eval/e0_expert_panel_20261031_v1'),manifest=str(E/'eval/e0_expert_panel_20261031_v1/MANIFEST.json'),manifest_sha256=sha(E/'eval/e0_expert_panel_20261031_v1/MANIFEST.json'))
 models=[]
 for case,seed,exp in [('fm42',42,'motiona100_20261027_v2_push_s42'),('fm43',43,'motiona100_20261027_v2_push_s43'),('i1e4w01',42,'explore_e4_swappref_s42'),('i2press43',43,'motiona100_20261029_v2_push_press_s43'),('e4w002',42,'explore_e4_swappref_w002_s42_20261029')]:
  cp=E/'checkpoints/pi05_aloha_full_base'/exp/'5000';proof=cp/'_CHECKPOINT_METADATA';assert proof.is_file();models.append(dict(case=case,training_seed=seed,checkpoint=str(cp),checkpoint_evidence=[dict(path=str(proof),sha256=sha(proof))]))
 for group,seed,prefix in [('fm42_e4w01',42,'i1'),('fm43_press43',43,'i2')]:
  for alpha in ('030','050','070'):
   receipt=I/group/f'a{alpha}.json';d=read(receipt);assert d.get('status')=='PASS_CPU_CHECKPOINT' and d.get('serialized_readback_exact');models.append(dict(case=prefix+'a'+alpha,training_seed=seed,checkpoint=d['output'],checkpoint_layout='params_assets_verified',checkpoint_evidence=[dict(path=str(receipt),sha256=sha(receipt)),dict(path=str(I/'SERVICE_ACCEPTANCE.json'),sha256=sha(I/'SERVICE_ACCEPTANCE.json'))],interpolation_alpha=int(alpha)/100,interpolation_group=group))
 out=[]
 for index,model in enumerate(models):
  for kind in ('e0','e1'):
   name=f"ainterp_20261031_{kind}_{model['case']}_r0";j=dict(template,**model);j.update(batch_id='a100_interp_20261031_v1',machine='a100-3',name=name,kind=kind,replicate=0,panel='original',smoke=False,service='plain',guidance_scale=1.,out=str(E/'eval/results'/name),port_base=60000+index*20+(0 if kind=='e0' else 10),schedule_group=10,duplicate_pending_remote=False,gpus_per_job=1)
   if kind=='e0':j['expert_panel']=panel
   else:j['panel_episode_count']=20
   out.append(j)
 return out

def admit():
 new=jobs()
 with (Q/'queue_revision.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);pointer=read(Q/'QUEUE_REVISION_CURRENT.json');old=read(pointer['registry']);existing={j['name'] for j in old['jobs']}
  if all(j['name'] in existing for j in new):atomic(R/'ADMITTED.json',dict(status='ALREADY_ADMITTED',utc=now(),jobs=[j['name'] for j in new],registry=pointer));return
  if any(j['name'] in existing for j in new):raise ValueError('Partial existing interpolation admission requires audit')
  old.update(parent_registry=pointer['registry'],parent_sha256=pointer['sha256'],created_utc=now(),reason='Authorized six interpolations plus four endpoints and same-batch E4w002 comparator; real CPU service acceptance')
  old['jobs']+=new;path=Q/'queue_revision_20261031_interp.json'
  with path.open('x') as f:json.dump(old,f,indent=2);f.write('\n')
  newptr=dict(registry=str(path),sha256=sha(path),created_utc=now(),reason=old['reason']);atomic(Q/'QUEUE_REVISION_CURRENT.json',newptr);atomic(R/'ADMITTED.json',dict(status='ADMITTED',utc=now(),jobs=[j['name'] for j in new],count=len(new),registry=newptr,service_acceptance=str(I/'SERVICE_ACCEPTANCE.json')))

def main():
 R.mkdir(parents=True,exist_ok=True)
 with (R/'admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   if ready():admit();return
   atomic(R/'heartbeat.json',dict(utc=now(),pid=os.getpid(),status='WAIT_REAL_CHECKPOINT_AND_SERVICE_ACCEPTANCE',checkpoint_status=read(I/'READY.json').get('status'),service_status=read(I/'SERVICE_ACCEPTANCE.json').get('status')));time.sleep(30)
  atomic(R/'TIMEOUT.json',dict(utc=now(),status='NEEDS_REVIEW_AFTER72H'))
if __name__=='__main__':main()
