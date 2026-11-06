"""Offline matched-noise 14D action sensitivity; never performs simulation."""
import argparse,json,sys,time,hashlib,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1]
TASKS=['beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell','handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad']
MODELS={'ctrl42':('plain','s3B_ctrl_5k_g8/5000'),'FM42':('plain','motiona100_20261027_v2_push_s42/5000'),'P':('p','sep2x2_20261105_plain_s42/4000'),'bn42':('craft','craft_20261101_obj14_fmonly_s42/4000'),'bn43':('craft','craft_20261104_obj14_fmonly_s43/4000'),'C':('c','sep2x2_20261105_componly_s42/4000'),'S':('s','sep2x2_20261105_seponly_s42/4000')}

def checkpoint(role):
 suffix=MODELS[role][1]
 for root in [E/'checkpoints/pi05_aloha_full_base',Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints/pi05_aloha_full_base'),Path('/data/yandong_claude_xfer/fore_eae/checkpoints/pi05_aloha_full_base')]:
  if (root/suffix/'params/_METADATA').is_file():return root/suffix
 raise FileNotFoundError('Existing checkpoint unavailable on this cluster: '+role)

def prepare():
 import numpy as np
 panel=[];root=E/'eval/results/ck_heldout/e0';coverage={}
 canonical=json.loads((E/'eval/blind_prompt_20261105/MANIFEST.json').read_text())['scenes']
 for task in TASKS:
  candidates=[]
  for meta in sorted((root/task).glob('episode*.json')):
   if '.error.' in meta.name or not meta.with_suffix('.npz').exists():continue
   d=json.loads(meta.read_text())
   with np.load(meta.with_suffix('.npz')) as z:frames=z['shot_frames']
   candidates.extend(dict(task=task,meta=str(meta),shot=int(i),frame=int(frame),language=d['language'],seed=d['seed']) for i,frame in enumerate(frames))
  if not candidates:
   for meta in sorted((E/'eval/results/ck_heldout/train'/task).glob('episode*.json')):
    if '.error.' in meta.name or not meta.with_suffix('.npz').exists():continue
    d=json.loads(meta.read_text())
    with np.load(meta.with_suffix('.npz')) as z:frames=z['shot_frames']
    language=d.get('language') or next(s['language'] for s in canonical if s['task']==task)
    candidates.extend(dict(task=task,meta=str(meta),shot=int(i),frame=int(frame),language=language,seed=d['seed'],source_fallback='existing training-demonstration observation cache; not E1; original task language from frozen E1 manifest') for i,frame in enumerate(frames))
  count=min(20,len(candidates));coverage[task]=dict(requested=20,available=len(candidates),selected=count)
  if count:panel.extend(candidates[int(i)] for i in np.linspace(0,len(candidates)-1,count,dtype=int))
 value=dict(protocol='fixed_obs_common_noise_language_sensitivity_v1',samples=panel,requested_frames_per_task=20,coverage=coverage,source_type='existing standard-task expert replay cache; NOT saved policy E1 rollouts',source_caveat='No existing raw E1 camera observation archives found. This auxiliary panel is explicitly separate from requested E1-rollout panel; tasks with fewer than20 cached frames retain their actual sample count, without duplicates; no simulation is launched.',wrong_manifest=str(E/'eval/blind_prompt_20261105/MANIFEST.json'),metrics='Frobenius L2 and RMS over executed14D; common Gaussian noise for all3 conditions and models')
 p=HERE/'PANEL.json'
 if p.exists():assert json.loads(p.read_text())==value
 else:p.write_text(json.dumps(value,indent=2)+'\n')
 print('PANEL_READY',len(panel))

def probe(role,out):
 import numpy as np
 sys.path.insert(0,str(E/'training'));import eae_config
 eae_config.POLICY=E/'eval/craft_h20_20261101/openpi_snapshot';eae_config.prepare_imports()
 sys.path.insert(0,str(E/'eval'));sys.path.insert(0,str(E/'training/small_pilots_20261105'))
 service=MODELS[role][0]
 if service=='craft':
  import craft_serve_20261031;craft_serve_20261031.install()
 elif service in ['p','c','s']:
  import serve;serve.install(service)
 from openpi.policies import policy_config
 from eae_serve import raw_observation
 _,cfg=eae_config.build_config(variant='check',exp_name='offline_language_sensitivity')
 cp=checkpoint(role);policy=policy_config.create_trained_policy(cfg,cp,sample_kwargs={'num_steps':10})
 panel=json.loads((HERE/'PANEL.json').read_text());wrong=json.loads(Path(panel['wrong_manifest']).read_text())['wrong_map'];rows=[];cache={};out.mkdir(exist_ok=True,parents=True)
 input_map=json.loads((HERE/'INPUT_MAP.json').read_text()) if (HERE/'INPUT_MAP.json').exists() else {}
 for n,s in enumerate(panel['samples']):
  if s['meta'] not in cache:
   cache.clear();path=Path(input_map.get(s['meta'],s['meta']));meta=json.loads(path.read_text());cache[s['meta']]=(meta,dict(np.load(path.with_suffix('.npz'))))
  meta,z=cache[s['meta']];images=[z[k][s['shot']] for k in ['head','left','right']];state=z['qpos'][s['frame']]
  noise=np.random.default_rng(np.random.SeedSequence([62061106,TASKS.index(s['task']),s['frame']])).normal(size=(50,32)).astype(np.float32)
  languages=[s['language'],'',wrong[s['task']]['language']]
  actions=[np.asarray(policy.infer(raw_observation(images,state,lang),noise=noise)['actions'])[:50,:14] for lang in languages]
  assert all(a.shape==(50,14) and np.isfinite(a).all() for a in actions)
  row=dict(task=s['task'],frame=s['frame'],source=s['meta'],empty_l2=float(np.linalg.norm(actions[1]-actions[0])),wrong_l2=float(np.linalg.norm(actions[2]-actions[0])),empty_rms=float(np.sqrt(np.mean((actions[1]-actions[0])**2))),wrong_rms=float(np.sqrt(np.mean((actions[2]-actions[0])**2))))
  rows.append(row);(out/'PROGRESS.json').write_text(json.dumps(dict(role=role,done=n+1,total=len(panel['samples']),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
  with (out/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 metrics={k:dict(zip(['p10','p25','median','p75','p90'],np.quantile([r[k] for r in rows],[.1,.25,.5,.75,.9]).tolist())) for k in ['empty_l2','wrong_l2','empty_rms','wrong_rms']}
 (out/'RESULT.json').write_text(json.dumps(dict(status='COMPLETE',role=role,checkpoint=str(cp),n=len(rows),metrics=metrics,source_type=panel['source_type'],source_caveat=panel['source_caveat'],trained=False,simulator_started=False),indent=2)+'\n')
 print(json.dumps(metrics),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--role',choices=list(MODELS));p.add_argument('--out',type=Path);a=p.parse_args()
 prepare() if a.prepare else probe(a.role,a.out)
