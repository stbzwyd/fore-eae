"""CPU preparation for one larger paired evaluation; never starts a GPU process."""
import argparse, hashlib, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
E=HERE.parents[1]
CF16='beat_block_hammer blocks_ranking_size click_alarmclock click_bell handover_block move_can_pot move_pillbottle_pad move_stapler_pad blocks_ranking_rgb handover_mic place_mouse_pad place_object_basket place_container_plate place_can_basket stack_blocks_two place_object_scale'.split()
HELD8='adjust_bottle place_shoe place_object_stand stack_blocks_three stack_bowls_two shake_bottle rotate_qrcode move_playingcard_away'.split()
VAR6='beat_block_hammer click_alarmclock click_bell move_can_pot move_pillbottle_pad move_stapler_pad'.split()

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode();p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Refusing to overwrite frozen preparation: '+str(p))
    else:p.write_bytes(data)

def prepare():
    contract=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_eval_contract.json'
    tasks=sorted(json.loads(contract.read_text())['panels']);assert len(tasks)==50 and len(set(CF16+HELD8))==24 and set(CF16+HELD8)<=set(tasks)
    forbidden_path=E/'eval/scene_manifest_20261029_100pt/FORBIDDEN_SEEDS.json'
    forbidden=set(json.loads(forbidden_path.read_text())['forbidden_seeds'])
    reserved={t:dict(first_seed=610000000+i*100000,candidate_count=1000,target_accepted=20) for i,t in enumerate(tasks)}
    assert not any(x['first_seed']<=s<x['first_seed']+x['candidate_count'] for s in forbidden for x in reserved.values())
    plan=dict(schema_version=1,batch_id='scaleup_20261104_fresh_v1',status='CANDIDATES_FROZEN_NOT_ACCEPTED_SCENES',source_contract=str(contract),source_contract_sha256=sha(contract),historical_exclusion=str(forbidden_path),historical_exclusion_sha256=sha(forbidden_path),tasks50=tasks,cf_train_tasks16=CF16,cf_unseen_tasks8=HELD8,cf_unseen_is_not_base_training_unseen=True,variant_tasks6=VAR6,episodes=list(range(20)),e0_noise_replicates=[0,1],e1_noise_replicates=[0],candidates=reserved,seed_reservation='610000000..614900999 reserved only for evaluation; training expansion uses 2000000..2000049',e1_cases_per_model=1000,e0_scenes_per_model=480,e0_scene_noise_pairs_per_model=960,variant_cases_per_model=240,core_models=['expanded_fm','expanded_bottleneck'],preliminary_models=['ctrl42','fm42','bottleneck42'],scene_selection='First20 stable original-expert successes per task, no learned policy outcome filtering',e0_support_rule='Generate instrumented expert cache and judge-support inventory; unsupported conditions reported separately, not failures',historical_original160_is_fresh_test=False,h20_shared_root='/data/yandong_claude_xfer/fore_eae',proposed_scene_output=str(HERE/'fresh_scenes'),candidate_overlap_known_historical_seeds=0,training_candidate_overlap=0)
    write(HERE/'EVAL_PLAN.json',plan)
    ck=E/'checkpoints/pi05_aloha_full_base'
    models={'ctrl42':{'checkpoint':str(ck/'s3B_ctrl_5k_g8/5000'),'service':'plain'},'fm42':{'checkpoint':str(ck/'motiona100_20261027_v2_push_s42/5000'),'service':'plain'},'bottleneck42':{'checkpoint':str(ck/'craft_20261101_obj14_fmonly_s42/4000'),'service':'craft'},'expanded_fm':{'checkpoint':None,'service':'plain','status':'AWAIT_MATCHED_EXPANDED_TRAINING'},'expanded_bottleneck':{'checkpoint':None,'service':'craft','status':'AWAIT_MATCHED_EXPANDED_TRAINING'}}
    write(HERE/'MODEL_REGISTRY.json',models)
    print(json.dumps({'plan':str(HERE/'EVAL_PLAN.json'),'tasks':50,'e0_tasks':24,'variant_tasks':6,'gpu_launched':False}))

def jobs(a):
    plan=json.loads((HERE/'EVAL_PLAN.json').read_text());root=a.scene_root.resolve();freeze=json.loads((root/'MANIFEST.json').read_text());assert freeze['status']=='FROZEN_COMPLETE' and freeze['plan_sha256']==sha(HERE/'EVAL_PLAN.json')
    models=json.loads(a.models.read_text());selected=a.select.split(',');out=a.output.resolve();jobs=[]
    subset=a.tasks.split(',') if getattr(a,'tasks',None) else None
    if subset is not None:
        assert len(subset)==len(set(subset)) and set(subset)<=set(freeze['tasks'])
    for mi,name in enumerate(selected):
        m=models[name]
        if not m.get('checkpoint'):raise ValueError('Model checkpoint not ready: '+name)
        groups=[('e0',plan['cf_train_tasks16']+plan['cf_unseen_tasks8'],[0])] if name=='b0_calibration' else [('e1',plan['tasks50'],[0]),('e0',plan['cf_train_tasks16']+plan['cf_unseen_tasks8'],[0,1])]
        if getattr(a,'e0_only',False):groups=[g for g in groups if g[0]=='e0']
        for kind,tasks,reps in groups:
            if subset is not None:tasks=[t for t in tasks if t in subset]
            for task in tasks:
                for rep in reps:
                    label=f'scaleup1104_{a.label}_{kind}_{name}_{task}_r{rep}'
                    job=dict(batch_id=plan['batch_id']+'_'+a.label,machine=a.machine,name=label,kind=kind,case=name,checkpoint=m['checkpoint'],service=m['service'],replicate=rep,tasks=[task],episodes=list(range(20)),out=str(out/'results'/label),scene_panel=str(root/'panels'),port_base=50000+len(jobs)*10,max_retries=3,scene_manifest=str(root/'MANIFEST.json'),scene_manifest_sha256=sha(root/'MANIFEST.json'),noise_repeats_are_not_independent_scenes=True)
                    if kind=='e0':job['expert_panel']=dict(root=str(root/'expert'),manifest=str(root/'expert/MANIFEST.json'),manifest_sha256=sha(root/'expert/MANIFEST.json'))
                    if 'checkpoint_receipt'in m:job['checkpoint_receipt']=m['checkpoint_receipt']
                    if 'interface' in m:job['interface']=m['interface']
                    if name=='b0_calibration':job.update(variant='base',conditions=['step'])
                    write(out/'jobs'/(label+'.json'),job);jobs.append(dict(name=label,job=str(out/'jobs'/(label+'.json'))))
    write(out/'JOBS.json',dict(batch_id=plan['batch_id']+'_'+a.label,status='READY_MANIFESTS_NOT_LAUNCHED',jobs=jobs));print(json.dumps({'jobs':len(jobs),'manifest':str(out/'JOBS.json')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True);s.add_parser('prepare');j=s.add_parser('jobs');j.add_argument('--scene-root',type=Path,required=True);j.add_argument('--output',type=Path,required=True);j.add_argument('--models',type=Path,default=HERE/'MODEL_REGISTRY.json');j.add_argument('--select',default='fm42,bottleneck42');j.add_argument('--label',required=True);j.add_argument('--tasks',help='Optional frozen task subset');j.add_argument('--e0-only',action='store_true');j.add_argument('--machine',choices=['a100-3','h20-3','h20-4'],required=True);a=p.parse_args();prepare() if a.command=='prepare' else jobs(a)
