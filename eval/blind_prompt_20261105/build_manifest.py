"""Freeze the 80 scenes, prompt permutation and twelve jobs; CPU only."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
BATCH = 'h20_blind_prompt_20261105_v1'


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_once(p, value):
    text = json.dumps(value, indent=2, ensure_ascii=False)+'\n'
    if p.exists() and p.read_text() != text: raise ValueError('Frozen manifest differs: '+str(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def freeze(snapshot):
    spec = snapshot['spec']; tasks = spec['tasks']; episodes = sorted(spec['episodes'])[:10]
    if len(tasks) != 8 or episodes != list(range(20,30)): raise ValueError('Expected bnsdev screen2 first ten episodes')
    source = Path(spec['scene_panel']); scenes=[]; hashes={}; wrong={}
    panels = {}
    for task in tasks:
        p=source/f'{task}.json'; panels[task]=json.loads(p.read_text())['accepted']; hashes[str(p)]=digest(p)
        scenes.extend(dict(task=task, episode=ep, **panels[task][ep]) for ep in episodes)
    for i, task in enumerate(tasks):
        target=tasks[(i+1)%len(tasks)]
        wrong[task]=dict(target_task=target, language=panels[target][episodes[0]]['language'], source_episode=episodes[0])
    videos=[dict(task=t,episode=episodes[0]) for t in tasks]+[dict(task=t,episode=episodes[1]) for t in tasks[:2]]
    return dict(protocol='blind_prompt_20261105_v1', batch_id=BATCH, tasks=tasks, episodes=episodes,
        scenes=scenes, source_scene_panel=str(source), source_sha256=hashes, wrong_map=wrong,
        video_scenes=videos, execute=spec['execute'], replicate=spec.get('replicate',0),
        camera_keys=['head_camera','left_camera','right_camera'],
        noise='unchanged eae_run.noise: [42, scene_seed, episode, call], shape(50,32)',
        intervention='only request.lang; original environment instruction and state/noise unchanged',
        models=['ctrl42','fm42','bottleneck42','bottleneck43'], conditions=['original','empty','wrong'],
        expected_scenes_per_job=80, total_rollouts=960,
        interpretation='Language dependence on this panel; empty/wrong robustness alone does not prove memorization. Wrong-prompt failure alone does not prove correct command following.')


def build_models(snapshot):
    models={}
    for short, group in [('fm42','bns43_fm42'),('bottleneck42','bns43_control42'),('bottleneck43','bns43_control43')]:
        old=next(j for j in snapshot['registry']['jobs'] if j['model_group']==group and j['kind']=='e1')
        models[short]={k:copy.deepcopy(old[k]) for k in ('checkpoint','checkpoint_layout','checkpoint_receipt','checkpoint_evidence','service','training_seed')}
    models['ctrl42']=dict(status='WAIT_EXISTING_SHARED_CHECKPOINT_RECEIPT', checkpoint='', checkpoint_layout='params_assets_verified',
        checkpoint_receipt='', checkpoint_evidence=[],service='plain',training_seed=42,
        description='s3B_ctrl_5k_g8/5000: B0-adapted no-CF control, not raw official pretrained pi0.5')
    return models


def jobs(manifest, models):
    values=[]
    for mi, model in enumerate(manifest['models']):
        for ci, condition in enumerate(manifest['conditions']):
            name=f'blind_20261105_{model}_{condition}_e1_r0'
            job=dict(copy.deepcopy(models[model]),name=name,model=model,case='blind_'+model,model_group='blind_'+model,
                condition=condition,kind='e1',machine='h20-4',batch_id=BATCH,
                tasks=manifest['tasks'],episodes=manifest['episodes'],execute=manifest['execute'],replicate=manifest['replicate'],
                scene_panel=manifest['source_scene_panel'],out=str(SHARED/'eval/results'/name),
                prompt_manifest=str(ROOT/'eval/blind_prompt_20261105/MANIFEST.json'),
                gpus_per_job=1,sims_per_gpu=2,port_base=64100+10*(mi*3+ci),max_retries=0,
                purpose='Measure original-task execution under original/empty/other-task language; same-model three-way matched scenes',
                priority=ci*4+mi)
            values.append(job)
    return dict(batch_id=BATCH,machine='h20-4',sealed=True,jobs=values,
        stage='WAIT_BNS_AND_PILOT_EVAL',report_interpretation=manifest['interpretation'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--models',type=Path);a=p.parse_args()
    source=json.loads(a.snapshot.read_text());m=freeze(source);write_once(HERE/'MANIFEST.json',m)
    models=json.loads(a.models.read_text()) if a.models else build_models(source)
    write_once(HERE/'MODELS.json',models);write_once(HERE/'REGISTRY.json',jobs(m,models))
    gate=dict(required_e1=[str(Path(j['out'])/'summary.json') for j in source['jobs_selected']
                          if j['kind']=='e1' and j['model_group']=='bns43_control43'],
        reason='After s43 E1, layer4 is the first single-GPU evaluation priority; fresh four-GPU training requests take precedence')
    write_once(HERE/'GATES.json',gate)
    print(json.dumps(dict(status='FROZEN',scenes=80,jobs=12,rollouts=960,manifest_sha256=digest(HERE/'MANIFEST.json'),gpu_started=False)))


if __name__=='__main__':main()
