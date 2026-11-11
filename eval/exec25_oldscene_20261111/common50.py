"""New model identities with the unchanged historical 50x20 scene contract."""
import hashlib,json,os
from pathlib import Path
CODE=Path(__file__).resolve().parent;E=CODE.parents[1]
BASE=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
FORE=next(p for p in E.parents if p.name=='fore');OLD=FORE/'v2/runs/20261010_v14_benchmarks/evaluation/20261013_padding20'
RUN=E;REPO_ID='fore/robotwin2_clean50x50_official_pi05';MODE='PI05_OLD_SCENES_EXEC25_DIAGNOSTIC'
JOB=json.loads(Path(os.environ['FORE_EXEC25_JOB']).read_text());HERE=Path(JOB['runtime']);CHECKPOINT=Path(JOB['checkpoint']);PORT=JOB['port']
def atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def contract():return json.loads((BASE/'official_eval_contract.json').read_text())
def selections(stage):
 assert stage=='all';return [dict(task=JOB['task'],**s) for s in contract()['panels'][JOB['task']]['scenes']]
def source_check():
 cfg=contract();assert sha(BASE/'official_eval_contract.json')==JOB['historical_contract_sha256']
 assert (cfg['action_horizon'],cfg['execute_steps'],cfg['denoise_steps'])==(50,50,10)
 assert cfg['noise_contract']==JOB['noise_contract']
 assert (JOB['execute_steps'],JOB['horizon'],JOB['denoise_steps'])==(25,50,10)
 panel=cfg['panels'][JOB['task']];assert sha(panel['path'])==panel['sha256']
 assert [dict(episode=i,**x) for i,x in enumerate(json.loads(Path(panel['path']).read_text())['accepted'])]==panel['scenes']
 return json.loads((HERE/'official_launcher_ready.json').read_text())
def identity(scene,registration):
 return dict(scene,mode=MODE,checkpoint=str(CHECKPOINT),step=JOB['checkpoint_step'],total_optimizer_updates=JOB['total_optimizer_updates'],protocol='clean',
  horizon=50,execute_steps=25,denoise_steps=10,model=JOB['model'],interface=JOB['interface'],
  registration_sha256=JOB['immutable_descriptor_sha256'],norm_stats_sha256=registration['norm_stats_sha256'],
  scene_panel_sha256=contract()['panels'][scene['task']]['sha256'],policy_source='official_openpi_jax_ema_with_registered_interface',
  training_action_parameterization='arm_delta_gripper_absolute',policy_output='absolute14_native_output_transforms',
  custom_padding_constraint=False,smoothing=False,noise_contract='numpy_seedsequence_42_scene_episode_call_v1',
  historical_baseline_batch=str(BASE),comparison_scope='exec25_on_exact_hist50_core8_scenes',actual_host=JOB['host'])
def episode_dir(scene):return Path(JOB['out'])/'episodes'/scene['task']/f"episode{scene['episode']:03d}"
def existing(scene,registration,verify_hashes=False):
 p=episode_dir(scene)/'result.json'
 if not p.exists():return None
 d=json.loads(p.read_text());assert d['complete'] and all(d.get(k)==v for k,v in identity(scene,registration).items())
 return d
