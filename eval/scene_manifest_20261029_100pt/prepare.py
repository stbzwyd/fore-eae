"""CPU-only source/seed audit and candidate plan; never publishes final MANIFEST."""
import concurrent.futures, datetime, hashlib, json, pathlib, zipfile

HERE=pathlib.Path(__file__).resolve().parent
E=HERE.parents[1]
FORE=next(p for p in E.parents if p.name=='fore')
TASKS=(E/'eval/dev_8.txt').read_text().split()
CONTRACT=FORE/'v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_eval_contract.json'
DOWNLOAD=FORE/'v2/runs/20261010_v14_benchmarks/download_manifest.json'
DATA=E/'training/cf_demos/dev8_ep0_29_plus_push_press_20261027_v1'

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write_new(p,value):
    data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data, f'Immutable preparation differs: {p}'
    else:
        with p.open('xb')as f:f.write(data)

def main():
    HERE.mkdir(parents=True,exist_ok=True)
    if (HERE/'PREPARATION.json').exists():
        print(json.dumps({'status':'EXISTING_PREPARATION','path':str(HERE/'PREPARATION.json')}));return
    sources={};categories={};audit={};errors=[]
    def pin(p):
        p=pathlib.Path(p).resolve();sources[str(p)]=sha(p);return str(p)
    def add(category,seeds):categories.setdefault(category,set()).update(int(s)for s in seeds)
    pin(DOWNLOAD);archives=[a for a in read(DOWNLOAD)['files']if a['benchmark']=='robotwin'];assert len(archives)==50
    base=[]
    for a in archives:
        p=pathlib.Path(a['destination']);assert p.is_file() and p.stat().st_size==a['size']
        with zipfile.ZipFile(p)as z:
            names=[n for n in z.namelist()if n.endswith('/seed.txt')];assert len(names)==1
            b=z.read(names[0]);seeds=[int(s)for s in b.split()];assert len(seeds)==50
        add('base_official_2500_train_episodes',seeds)
        base.append(dict(task=a['key'],archive=str(p),archive_expected_sha256=a['sha256'],archive_size=a['size'],seed_member=names[0],seed_member_sha256=hashlib.sha256(b).hexdigest(),seeds=seeds))
    audit['base']=dict(status='COMPLETE_50_ARCHIVE_SEED_MEMBERS',episodes=2500,archives=base,archive_full_rehash_performed=False,archive_integrity_provenance='Pinned original download+conversion receipts; currentsizeandZIPmemberCRC/readverified')
    pin(DATA/'segments.json');segments=read(DATA/'segments.json');cf_refs={}
    for s in segments:
        if 'seed'in s:add('cf_push_press_train_scenes',[s['seed']]);continue
        key=(s['source'],s['task'],s['episode'])
        if key not in cf_refs:
            p=E/'eval/results'/s['source']/s['task']/f"episode{s['episode']:03d}"/'result.json';r=read(p);pin(p)
            assert r['task']==s['task']and r['episode']==s['episode']and isinstance(r['seed'],int)
            cf_refs[key]=dict(path=str(p),seed=r['seed'],task=r['task'],episode=r['episode'])
            add('cf_push_press_train_scenes',[r['seed']])
    audit['cf']=dict(status='COMPLETE_SEGMENT_SOURCE_COVERAGE',segments=len(segments),seeded_segments=sum('seed'in s for s in segments),original_cf_scene_refs=list(cf_refs.values()),data_path=str(DATA))
    # Conservatively prohibit every candidate, including rejects/held-out scenes,
    # in the established private train panels, not only frames used for SFT.
    for p in sorted((E/'eval/scene_panels').glob('*/*.json')):
        r=read(p);pin(p)
        add('all_existing_scene_panels',[s['seed']for label in ['accepted','rejected']for s in r.get(label,[])if 'seed'in s])
    contract=read(CONTRACT);pin(CONTRACT)
    add('official_eval_E0_all50tasks',[s['seed']for p in contract['panels'].values()for s in p['scenes']])
    original={}
    for task in TASKS:
        p=contract['panels'][task];source=pathlib.Path(p['path']);pin(source)
        assert sha(source)==p['sha256']
        scenes=sorted(p['scenes'],key=lambda r:r['episode']);assert len(scenes)==20 and [s['episode']for s in scenes]==list(range(20))
        assert [dict(seed=s['seed'],language=s['language'])for s in scenes]==read(source)['accepted'][:20]
        original[task]=scenes
    # Existing native result files supplement panel provenance, so any special
    # historical eval seed is explicitly excluded rather than assumed absent.
    result_paths=sorted((E/'eval/results').glob('*/*/episode*/result.json'))
    def load_result(p):
        b=p.read_bytes();r=json.loads(b)
        return p,r,hashlib.sha256(b).hexdigest()
    result_refs=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool:
        for p,r,h in pool.map(load_result,result_paths):
            if isinstance(r.get('seed'),int):
                add('all_existing_eval_result_seeds',[r['seed']]);result_refs.append(dict(path=str(p),sha256=h,seed=r['seed'],task=r.get('task'),episode=r.get('episode')))
            else:errors.append(dict(path=str(p),reason='Existingepisode result lacks integer scene seed'))
    assert not errors, errors[:3]
    for p in sorted((E/'eval').glob('variant_task*/*.json')):
        r=read(p)
        if isinstance(r,dict)and isinstance(r.get('cases'),list):
            pin(p);add('variant_eval_scenes',[s['seed']for s in r['cases']if 'seed'in s])
    forbidden=set().union(*categories.values())
    candidate={}
    for i,task in enumerate(TASKS):
        first=30000000+i*100000
        seeds=[s for s in range(first,first+4000)if s not in forbidden]
        assert len(seeds)==4000 and min(seeds)>=200000
        candidate[task]=dict(first_seed=first,candidate_seeds=seeds,target_accepted=80,maximum_candidates=4000)
    all_candidates=[s for t in TASKS for s in candidate[t]['candidate_seeds']]
    assert len(set(all_candidates))==len(all_candidates)and not forbidden.intersection(all_candidates)
    for p in [E/'eval/build_panels.py',E/'eval/eae_run.py',E/'eval/eae_launch.py',HERE/'prepare.py']:
        pin(p)
    exclusions=dict(status='PASS_COMPLETE_DECLARED_TRAIN_AND_EVAL_SEED_SOURCES',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),numeric_seed_exclusion_global=True,categories={k:sorted(v)for k,v in categories.items()},forbidden_seeds=sorted(forbidden),base_audit=audit['base'],cf_audit=audit['cf'],existing_eval_results=result_refs,existing_eval_result_count=len(result_refs),unresolved_seed_sources=errors,source_sha256=sources)
    write_new(HERE/'FORBIDDEN_SEEDS.json',exclusions)
    write_new(HERE/'ORIGINAL20.json',dict(source_contract=str(CONTRACT),source_contract_sha256=sha(CONTRACT),tasks=original,existing_20_not_regenerated=True))
    plan=dict(status='CANDIDATES_ONLY_NOT_FROZEN_SCENES',created_utc=exclusions['created_utc'],protocol='same_official_expert_acceptance_new_private_seeds_v1',machine='a100-3',tasks=TASKS,candidates=candidate,source_contract=str(CONTRACT),source_contract_sha256=sha(CONTRACT),forbidden_path=str(HERE/'FORBIDDEN_SEEDS.json'),forbidden_sha256=sha(HERE/'FORBIDDEN_SEEDS.json'),original20_path=str(HERE/'ORIGINAL20.json'),original20_sha256=sha(HERE/'ORIGINAL20.json'),new_seed_overlap_count=0,acceptance='Stable setup + checked_expert_rollout + env.plan_success AND env.check_success; no policy filtering',instruction='After successful expert: np.random.seed(seed);random.seed(seed);official.build_instruction(taskargs,info,eval_instruction,100)',split='Original20 episodes0-19; first20 new accepted screen2 episodes20-39; final60new accepted main_rest episodes40-99',final_manifest_written=False)
    write_new(HERE/'PREPARATION.json',plan)
    print(json.dumps(dict(status='CPU_PREPARED_NOT_FINAL',tasks=len(TASKS),original_scenes=160,new_target=640,candidate_budget=len(all_candidates),train_seed_episodes=2500,cf_refs=len(cf_refs),eval_results=len(result_refs),forbidden_numeric_seeds=len(forbidden),candidate_overlap=0,plan=str(HERE/'PREPARATION.json'))))

if __name__=='__main__':main()
