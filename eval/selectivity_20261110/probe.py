"""Frozen step-boundary proxy panel; CPU preparation or offline policy inference."""
import argparse,collections,datetime,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;E=HERE.parents[1]
MODELS=json.loads((HERE/'MODELS.json').read_text())
TASKS=['beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell','handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad']
def read(p):return json.loads(Path(p).read_text())
def put(p,d):
 p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def freeze(p,d):
 if p.exists():assert read(p)==d,'Frozen panel differs; use a new version, never overwrite'
 else:p.write_text(json.dumps(d,indent=2)+'\n')
def checkpoint(role):
 for base in [E/'checkpoints/pi05_aloha_full_base',Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints/pi05_aloha_full_base')]:
  p=base/MODELS[role]['checkpoint_suffix']
  if (p/'params/_METADATA').is_file() and (p/'assets').is_dir():return p
 raise FileNotFoundError('Required existing checkpoint unavailable: '+role)
def prepare():
 samples=[];coverage={}
 for ti,task in enumerate(TASKS):
  files=sorted((E/'eval/results/ck_heldout/e0'/task).glob('episode*.json'));source='old_core_e0_expert_cache'
  files=[p for p in files if '.error.' not in p.name and p.with_suffix('.npz').exists()]
  if not files:
   files=sorted((E/'eval/results/ck_heldout/train'/task).glob('episode*.json'));source='TRAIN_EXPERT_CACHE_FALLBACK_NOT_HELDOUT'
  bins={'boundary':[],'mid':[]}
  for p in files:
   if '.error.' in p.name or not p.with_suffix('.npz').exists():continue
   d=read(p)
   with np.load(p.with_suffix('.npz')) as z:frames=np.asarray(z['shot_frames'])
   for shot,frame in enumerate(frames):
    frame=int(frame);st=next(((j,v) for j,v in enumerate(d['steps']) if v['start']<=frame<v['end']),None)
    if st is None:continue
    j,v=st;dist=min(frame-v['start'],v['end']-1-frame)
    group='boundary' if dist<=5 else ('mid' if dist>10 else None)
    alts=[{'kind':a['kind'],'caption':a['caption']} for a in v.get('counterfactuals',[]) if a['kind'] in ['arm','object','motion'] and a['caption']!=v['caption']]
    alts=list({(a['kind'],a['caption']):a for a in alts}.values())
    if group is None or not alts:continue
    sid=hashlib.sha256(f'{p}|{frame}|{j}'.encode()).hexdigest()[:20]
    bins[group].append(dict(id=sid,task=task,episode=d['episode'],seed=d['seed'],meta=str(p),npz=str(p.with_suffix('.npz')),meta_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),shot=shot,frame=frame,step=j,step_start=v['start'],step_end_exclusive=v['end'],distance_to_endpoint=dist,stratum=group,original=v['caption'],alternatives=alts,source=source))
  coverage[task]={}
  for gi,group in enumerate(['boundary','mid']):
   pool=bins[group];idx=np.random.default_rng(np.random.SeedSequence([20261110,ti,gi])).choice(len(pool),size=min(20,len(pool)),replace=False)
   chosen=[pool[int(i)] for i in sorted(idx)];samples.extend(chosen)
   coverage[task][group]=dict(available=len(pool),selected=len(chosen),requested=20,source=source,alternative_kinds=dict(collections.Counter(a['kind'] for s in chosen for a in s['alternatives'])))
 assert len({s['id'] for s in samples})==len(samples)
 panel=dict(protocol='step_boundary_proxy_v1',samples=samples,coverage=coverage,noise='SeedSequence([20261110,task_index,episode,frame]),normal50x32,float32; common across all instructions/models',boundary='Within5 frames of current step start or last frame; existing camera stride10',mid='More than10 frames from both endpoints; existing camera frames only',held8='INPUT_MISSING_RGB: frozen held8 expert PKL is planner/state material, not this panel',not_actual_counterfactual_divergence=True)
 freeze(HERE/'PANEL.json',panel);freeze(HERE/'COVERAGE.json',coverage)
 plan=dict(status='CPU_PREPARED_NO_INFERENCE',panel=str(HERE/'PANEL.json'),panel_sha256=hashlib.sha256((HERE/'PANEL.json').read_bytes()).hexdigest(),samples=len(samples),models=MODELS,priority='LOWER_THAN_R1_S43_IOQ',held8=panel['held8'],inputs=sorted({s[k] for s in samples for k in ['meta','npz']}))
 freeze(HERE/'PLAN.json',plan);print(json.dumps(dict(samples=len(samples),coverage=coverage)))
def aggregate(rows):
 summary={}
 for kind in ['empty','arm','object','motion']:
  value={}
  for group in ['boundary','mid']:
   frame=collections.defaultdict(list)
   for r in rows:
    if r['kind']==kind and r['stratum']==group:frame[r['sample_id']].append(r)
   arr=np.array([[np.mean([r[k] for r in rr]) for k in ['l2','rms']] for rr in frame.values()])
   value[group]=dict(frames=len(frame),mean_l2=float(arr[:,0].mean()) if len(arr) else None,mean_rms=float(arr[:,1].mean()) if len(arr) else None,median_l2=float(np.median(arr[:,0])) if len(arr) else None)
  num=value['boundary']['mean_l2'];den=value['mid']['mean_l2'];value.update(numerator_mean_l2=num,denominator_mean_l2=den,ratio=num/den if num is not None and den else None);summary[kind]=value
 return summary
def probe(role,out):
 sys.path.insert(0,str(E/'training'));import eae_config
 eae_config.POLICY=E/'eval/craft_h20_20261101/openpi_snapshot';eae_config.prepare_imports()
 sys.path[:0]=[str(E/'eval'),str(E/'training/small_pilots_20261105'),str(E/'training/scaleup_20261104')]
 svc=MODELS[role]['service']
 if svc=='craft':
  import craft_serve_20261031;craft_serve_20261031.install()
 elif svc=='p':
  import serve;serve.install('p')
 elif svc in ['raw_prefix','bottleneck']:
  import serve_scale;serve_scale.install(svc)
 from openpi.policies import policy_config
 from eae_serve import raw_observation
 _,cfg=eae_config.build_config(variant='check',exp_name='step_boundary_selectivity')
 cp=checkpoint(role);policy=policy_config.create_trained_policy(cfg,cp,sample_kwargs={'num_steps':10})
 panel=read(HERE/'PANEL.json');out.mkdir(exist_ok=True,parents=True);rows=[];cache={}
 if (out/'RESULT.json').exists():raise FileExistsError('Preserve prior result; use a new attempt output')
 for i,s in enumerate(panel['samples']):
  if s['npz'] not in cache:
   cache.clear()
   with np.load(s['npz']) as z:cache[s['npz']]={k:z[k] for k in ['head','left','right','qpos']}
  z=cache[s['npz']];images=[z[k][s['shot']] for k in ['head','left','right']];state=z['qpos'][s['frame']]
  noise=np.random.default_rng(np.random.SeedSequence([20261110,TASKS.index(s['task']),s['episode'],s['frame']])).normal(size=(50,32)).astype(np.float32)
  def infer(text):
   a=np.asarray(policy.infer(raw_observation(images,state,text),noise=noise)['actions'])[:50,:14]
   assert a.shape==(50,14) and np.isfinite(a).all();return a
  original=infer(s['original'])
  for alt in [{'kind':'empty','caption':''},*s['alternatives']]:
   delta=infer(alt['caption'])-original;rows.append(dict(sample_id=s['id'],task=s['task'],stratum=s['stratum'],kind=alt['kind'],original=s['original'],alternative=alt['caption'],l2=float(np.linalg.norm(delta)),rms=float(np.sqrt(np.mean(delta**2)))))
  put(out/'PROGRESS.json',dict(role=role,done=i+1,total=len(panel['samples']),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),panel_protocol=panel['protocol']))
  put(out/'ROWS.json',rows)
 summary=aggregate(rows)
 put(out/'RESULT.json',dict(status='COMPLETE_CORE_PROXY_ONLY',role=role,checkpoint=str(cp),panel_sha256=hashlib.sha256((HERE/'PANEL.json').read_bytes()).hexdigest(),summary=summary,by_task={t:aggregate([r for r in rows if r['task']==t]) for t in TASKS},rows=len(rows),held8='INPUT_MISSING_RGB',interpretation='Response magnitude, not response direction or proof of selective understanding; boundary proxy is not actual CF branch divergence',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--role',choices=list(MODELS));p.add_argument('--out',type=Path);a=p.parse_args()
 if a.prepare:prepare()
 else:
  if not a.role or not a.out:p.error('--role and --out are required for inference')
  probe(a.role,a.out)
