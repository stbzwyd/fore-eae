from reorder_common import *
JOB=read(os.environ['FORE_REUSE50_JOB']);HERE=Path(JOB['runtime']);RUN=E;FORE=next(p for p in E.parents if p.name=='fore');CHECKPOINT=Path(JOB['checkpoint']);PORT=JOB['port'];REPO_ID='fore/robotwin2_clean50x50_official_pi05';MODE='REORDER_CLOSED_LOOP_20261117'
def source_check():
 assert JOB['condition'] in ['stepcmd','original_stepcmd'];assert JOB['checkpoint']==read(W/'PLAN.json')['models'][JOB['model']]['checkpoint']
 return read(HERE/'official_launcher_ready.json')
def selections(stage):return [s for s in read(W/'PLAN.json')['scenes'][JOB['task']] if s['episode'] in JOB['episodes']]
def episode_dir(scene):return Path(JOB['out'])/'episodes'/scene['task']/f"episode{scene['episode']:03d}"
def identity(scene,registration):
 return dict(scene,checkpoint=str(CHECKPOINT),model=JOB['model'],interface=JOB['interface'],condition='reordered_stepcmd' if JOB['condition']=='stepcmd' else 'original_stepcmd',step=JOB['step'],execute_steps=50,max_execute_steps=50,execution_schedule='fixed50' if JOB['condition']=='taskcmd' else 'step_advance_immediate_replan_v2',horizon=50,denoise_steps=10,replicate=0,noise_contract='numpy_seedsequence_42_scene_episode_call_v1',actual_host=JOB['host'],norm_stats_sha256=registration['norm_stats_sha256'],registration_sha256=sha(HERE/'JOB.json'),protocol='clean_initial_scene_changed_semantic_goal')
def existing(scene,registration):
 r=read(episode_dir(scene)/'result.json')
 if not r.get('complete'):return None
 if JOB['condition']!='taskcmd':assert r.get('execution_schedule')=='step_advance_immediate_replan_v2','Do not mix older delayed command results'
 assert r['checkpoint']==str(CHECKPOINT) and r['seed']==scene['seed'] and r['condition']==('reordered_stepcmd' if JOB['condition']=='stepcmd' else 'original_stepcmd')
 return r

def contract():return read(read(PRIOR/'PANEL.json')['historical_contract'])
