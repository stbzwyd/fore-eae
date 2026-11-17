"""Adapter for the unchanged native policy server and execute50 runner."""
from closed_common import *
JOB=read(os.environ['FORE_REUSE50_JOB']);HERE=Path(JOB['runtime']);RUN=E
FORE=next(p for p in E.parents if p.name=='fore');CHECKPOINT=Path(JOB['checkpoint']);PORT=JOB['port']
REPO_ID='fore/robotwin2_clean50x50_official_pi05';MODE='STEP_COMMAND_CLOSED_LOOP_20261117'
def contract():return read(panel()['historical_contract'])
def source_check():
 p=panel();assert sha(p['historical_contract'])==p['historical_contract_sha256'];assert JOB['condition'] in p['conditions']
 assert JOB['checkpoint']==p['models'][JOB['model']]['checkpoint']
 assert sha(E/'eval/step_eval.py')==read(W/'SOURCE.json')['step_eval_sha256']
 return read(HERE/'official_launcher_ready.json')
def selections(stage):return [s for s in panel()['scenes'][JOB['task']] if s['episode'] in JOB['episodes']]
def episode_dir(scene):return Path(JOB['out'])/'episodes'/scene['task']/f"episode{scene['episode']:03d}"
def identity(scene,registration):
 return dict(scene,checkpoint=str(CHECKPOINT),model=JOB['model'],interface=JOB['interface'],condition=JOB['condition'],step=JOB['step'],execute_steps=50,max_execute_steps=50,execution_schedule='fixed50' if JOB['condition']=='taskcmd' else 'step_advance_immediate_replan_v2',horizon=50,denoise_steps=10,replicate=0,noise_contract='numpy_seedsequence_42_scene_episode_call_v1',actual_host=JOB['host'],norm_stats_sha256=registration['norm_stats_sha256'],protocol='clean',registration_sha256=sha(HERE/'JOB.json'),scene_panel_sha256=contract()['panels'][scene['task']]['sha256'])
def existing(scene,registration):
 r=read(episode_dir(scene)/'result.json')
 if not r.get('complete'):return None
 if JOB['condition']!='taskcmd':assert r.get('execution_schedule')=='step_advance_immediate_replan_v2','Do not mix older delayed command results'
 assert r['checkpoint']==str(CHECKPOINT) and r['condition']==JOB['condition'] and r['seed']==scene['seed']
 return r
